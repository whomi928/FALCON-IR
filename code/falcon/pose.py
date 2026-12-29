"""Pose refinement of matched answers (system python).  RANSAC inliers of the answered candidate are taken back to raw image
pixels through the ortho warp and paired with their map positions on the ground plane; yaw, position and height are solved
with pitch and roll from the metadata.  The camera centre replaces the answer unless the solve fails, has < MIN_INL inliers,
lands > MAX_SHIFT m away or gives an implausible height.  Needs the camera lens model in the metadata."""
import numpy as np
import cv2
from scipy.optimize import least_squares
from . import geom as G

MIN_INL, MAX_SHIFT, H_RANGE = 8, 40.0, (0.7, 1.5)
MAX_DYAW, MAX_RMS = 15.0, 6.0


def bilinear(a, y, x):
    y0, x0 = np.clip(np.floor(y).astype(int), 0, a.shape[0] - 2), np.clip(np.floor(x).astype(int), 0, a.shape[1] - 2); dy, dx = y - y0, x - x0
    return a[y0, x0] * (1 - dy) * (1 - dx) + a[y0, x0 + 1] * (1 - dy) * dx + a[y0 + 1, x0] * dy * (1 - dx) + a[y0 + 1, x0 + 1] * dy * dx


def pnp(r, U, V, pair, inl, return_meta=False):
    """-> (y, x, height, rms) camera centre in 1 m map pixels / metres, or None (with return_meta=True: (y, x, height, med_rms, dyaw))."""
    p0, p1 = pair["p0"][inl] / pair["s"], pair["p1"][inl] / pair["s"]
    if len(p0) < MIN_INL: return None
    u, v = bilinear(U, p0[:, 1], p0[:, 0]), bilinear(V, p0[:, 1], p0[:, 0])                  # template (x, y) -> raw image (u, v)
    s1 = pair.get("s1", 1); obj = np.c_[(p1[:, 0] + pair["x0"]) * s1, (p1[:, 1] + pair["y0"]) * s1, np.zeros(len(p1))].astype(np.float64)   # map (east, south, down), 1 m px
    img = np.c_[u, v].astype(np.float64)
    K = np.array([[r["cam_fx"], 0, r["cam_cx"]], [0, r["cam_fy"], r["cam_cy"]], [0, 0, 1]]); dist = np.array([r["cam_k1"], r["cam_k2"], r["cam_p1"], r["cam_p2"], r["cam_k3"]])
    o0 = obj.mean(0); obj_c = obj - o0; M = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])       # NED -> (east, south, down)
    def resid(q):
        Rwc = M @ G.rot(r["yaw"] + q[0], r["pitch"], r["roll"]) @ G.R_CB; C = q[-3:]
        rv = cv2.Rodrigues(Rwc.T)[0]; tv = -Rwc.T @ C
        return (cv2.projectPoints(obj_c, rv, tv, K, dist)[0][:, 0] - img).ravel()
    sol = least_squares(resid, np.r_[0.0, obj_c[:, 0].mean(), obj_c[:, 1].mean(), -r["alt"]], loss="soft_l1", f_scale=2.0)
    C = sol.x[-3:] + o0; rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    if C[2] >= 0: return None
    if return_meta:
        med_rms = float(np.median(np.hypot(sol.fun[0::2], sol.fun[1::2])))
        dyaw = (float(sol.x[0]) + 180.0) % 360.0 - 180.0
        return (C[1], C[0], -C[2], med_rms, dyaw)
    return (C[1], C[0], -C[2], rms)


def refine(r, U, V, raw, answer, alt):
    """Refined (y, x), or None to keep the answer."""
    res = pnp(r, U, V, raw, raw["inl"], return_meta=True)
    if res is None: return None
    py, px, hh, med_rms, dyaw = res
    ok = (
        np.hypot(py - answer[0], px - answer[1]) <= MAX_SHIFT
        and H_RANGE[0] <= hh / alt <= H_RANGE[1]
        and abs(dyaw) <= MAX_DYAW
        and med_rms <= MAX_RMS
    )
    return (py, px) if ok else None
