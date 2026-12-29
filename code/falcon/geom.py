"""Thermal frame + pose -> north-up ortho on the map's metre grid (dahiser_geom.py without GDAL or the d1 paths).
R_nb = Rz(yaw) Ry(pitch) Rx(roll) (FRD body -> NED), camera nadir-mounted and rotated -90 deg about its optical axis.
Ground assumed flat at `alt` below the UAV.  The Grid's projection comes from the map (preprocess)."""
import numpy as np
import cv2
from pyproj import Transformer

R_CB = np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])   # camera (x right, y down, z optical) -> body FRD


class Grid:
    def __init__(self, crs, E0, N0):
        self.E0, self.N0 = float(E0), float(N0); self.to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True); self.to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def yx(self, lat, lon):
        e, n = self.to_utm.transform(lon, lat); return self.N0 - n, e - self.E0

    def latlon(self, y, x):
        lon, lat = self.to_ll.transform(self.E0 + x, self.N0 - y); return lat, lon


def load_thermal(path):
    t = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    lo, hi = np.percentile(t, [1, 99])
    return np.clip((t - lo) / (hi - lo + 1e-6), 0, 1)


def rot(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rz @ Ry @ Rx


def grid_jacobian(grid, lat, lon, d=1e-4):
    """2x2 A with [dE_grid, dN_grid] = A @ [dN_true, dE_true] (metres), local to (lat, lon)."""
    mlat = 111132.92 - 559.82 * np.cos(2 * np.radians(lat)) + 1.175 * np.cos(4 * np.radians(lat))
    mlon = 111412.84 * np.cos(np.radians(lat)) - 93.5 * np.cos(3 * np.radians(lat))
    T = grid.to_utm.transform; e0, n0 = T(lon, lat); en, nn = T(lon, lat + d); ee, ne = T(lon + d, lat)
    return np.array([[en - e0, ee - e0], [nn - n0, ne - n0]]) / np.array([[d * mlat, d * mlon]])


ORTHO_BLOCK = 1 << 20                                          # pixels per row block in ortho()


def ortho(r, thermal, grid, g, anchor, return_uv=False, stop=None):
    """Warp a thermal frame onto a north-up grid aligned with the map, at g metres/px, with the UAV placed at anchor (lat, lon).
    -> (ortho, mask, (row0, col0)) and, with return_uv, the raw-image pixel of every template pixel; None if cancelled via stop()."""
    K = np.array([[r["cam_fx"], 0, r["cam_cx"]], [0, r["cam_fy"], r["cam_cy"]], [0, 0, 1]])
    dist = np.array([r["cam_k1"], r["cam_k2"], r["cam_p1"], r["cam_p2"], r["cam_k3"]])
    R = rot(r["yaw"], r["pitch"], r["roll"]) @ R_CB            # camera -> NED
    h = r["alt"]; H, W = thermal.shape
    lat, lon = anchor; A = grid_jacobian(grid, lat, lon); Eu, Nu = grid.to_utm.transform(lon, lat)
    border = np.concatenate([np.c_[np.linspace(0, W - 1, 40), np.full(40, y)] for y in (0, H - 1)] +
                            [np.c_[np.full(40, x), np.linspace(0, H - 1, 40)] for x in (0, W - 1)]).astype(np.float32)
    nrm = cv2.undistortPoints(border[:, None], K, dist)[:, 0]
    rmax = np.linalg.norm(nrm, axis=1).max() * 1.01
    rays = R @ np.c_[nrm, np.ones(len(nrm))].T
    ned = rays[:2] * (h / rays[2])                             # (dN, dE) true
    eg, ng = A @ ned
    c0 = int(np.floor((Eu + eg.min() - grid.E0) / g)); c1 = int(np.ceil((Eu + eg.max() - grid.E0) / g))
    r0 = int(np.floor((grid.N0 - (Nu + ng.max())) / g)); r1 = int(np.ceil((grid.N0 - (Nu + ng.min())) / g))
    # row blocks of at most ORTHO_BLOCK pixels: same numbers as the whole-grid version, but the float64 temporaries of a 2000 m frame's
    # 1 m grid (36 Mpx -> 4.6 GB) never exist at once (they pushed the Orin Nano into swap)
    nr, nc = r1 - r0, c1 - c0; u = np.empty((nr, nc), np.float32); v = np.empty((nr, nc), np.float32); ok = np.empty((nr, nc), bool)
    cols = np.arange(c0, c1) + 0.5; step = max(1, ORTHO_BLOCK // max(nc, 1))
    for i in range(0, nr, step):
        if stop is not None and stop(): return None
        cc, rr = np.meshgrid(cols, np.arange(r0 + i, min(r0 + i + step, r1)) + 0.5)
        dEg, dNg = grid.E0 + cc * g - Eu, grid.N0 - rr * g - Nu
        dN, dE = np.linalg.solve(A, np.stack([dEg.ravel(), dNg.ravel()]))
        pc = R.T @ np.stack([dN, dE, np.full_like(dN, h)])
        x, y = pc[0] / pc[2], pc[1] / pc[2]
        r2 = x * x + y * y
        rad = 1 + dist[0] * r2 + dist[1] * r2 ** 2 + dist[4] * r2 ** 3
        xd = x * rad + 2 * dist[2] * x * y + dist[3] * (r2 + 2 * x * x)
        yd = y * rad + dist[2] * (r2 + 2 * y * y) + 2 * dist[3] * x * y
        ub = (K[0, 0] * xd + K[0, 2]).reshape(cc.shape).astype(np.float32); vb = (K[1, 1] * yd + K[1, 2]).reshape(cc.shape).astype(np.float32)
        ok[i:i + len(ub)] = ((pc[2] > 0) & (np.sqrt(r2) <= rmax)).reshape(cc.shape) & (ub >= 0) & (ub <= W - 1) & (vb >= 0) & (vb <= H - 1)
        u[i:i + len(ub)], v[i:i + len(ub)] = ub, vb
    if stop is not None and stop(): return None
    out = cv2.remap(thermal, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (out, ok, (r0, c0), (u, v)) if return_uv else (out, ok, (r0, c0))
