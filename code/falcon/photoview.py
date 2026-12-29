"""Camera-perspective Photo-View (Ashutosh Pandey, branch ashutosh 44899d2 / 71bf539, code/falcon/photoview.py), as the hybrid's last
stage: the 1 m satellite map is rendered into the raw 320 x 256 thermal camera's view at a candidate (calibrated intrinsics and
the IMU attitude), XoFTR (croc's xoftr_ft_ms, fp16) matches the un-warped thermal frame against that rendering, and a PnP solve in
raw camera pixels gives the position.  render_sat_photoview and photoview_pnp are Ashutosh's code unchanged; run() is his
run_photoview with the hybrid's candidates passed in (his evaluator re-ran the search) and a deadline check.
Trigger: the hybrid gave no answer, or tilt = hypot(pitch, roll) >= 10 deg.  Accept: >= 20 homography inliers, >= 1.7 x the best
candidate > 50 m away, height 0.75-1.35 x alt, within 64 m of the candidate, and (no answer before, or >= 25 inliers to replace one)."""
import math
import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from . import cmatch as CM, config as C, geom as G, pose as PP

_CL = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
PV_BOX_CAP = 4_000_000


def _precomp_proj(r, grid, pad=96):
    """Precompute frame-constant ray ground offsets (ok, dEg, dNg) once per PV.run."""
    H, W = 256, 320
    Hp, Wp = H + 2 * pad, W + 2 * pad
    K = np.array([[r["cam_fx"], 0, r["cam_cx"]], [0, r["cam_fy"], r["cam_cy"]], [0, 0, 1]], dtype=np.float64)
    dist = np.array([r["cam_k1"], r["cam_k2"], r["cam_p1"], r["cam_p2"], r["cam_k3"]], dtype=np.float64)
    R = G.rot(r["yaw"], r["pitch"], r["roll"]) @ G.R_CB
    A = G.grid_jacobian(grid, r["lat_sc"], r["lon_sc"])

    uu, vv = np.meshgrid(np.arange(Wp, dtype=np.float32) - pad, np.arange(Hp, dtype=np.float32) - pad)
    nrm = cv2.undistortPoints(np.stack([uu.ravel(), vv.ravel()], axis=1)[:, None, :], K, dist)[:, 0]
    rays = R @ np.c_[nrm, np.ones(len(nrm))].T
    ok = rays[2] > 0.05
    ned = rays[:2] * (r["alt"] / np.where(ok, rays[2], 1.0))
    dEg, dNg = A @ ned
    return ok.reshape(Hp, Wp), dEg.reshape(Hp, Wp), dNg.reshape(Hp, Wp)


def _sample_bilinear(g1, mx, my, valid):
    """Gather bilinear 1 m samples at finite valid coords only, bounding heap to O(Hp*Wp)."""
    sat = np.zeros(mx.shape, np.float32)
    v = np.asarray(valid, dtype=bool) & np.isfinite(mx) & np.isfinite(my)
    if g1 is None or g1.shape[0] < 2 or g1.shape[1] < 2 or not v.any():
        return sat
    mx_v = mx[v]
    my_v = my[v]
    ix = np.clip(np.floor(mx_v).astype(np.intp), 0, g1.shape[1] - 2)
    iy = np.clip(np.floor(my_v).astype(np.intp), 0, g1.shape[0] - 2)
    dx = np.clip(mx_v - ix, 0.0, 1.0).astype(np.float32)
    dy = np.clip(my_v - iy, 0.0, 1.0).astype(np.float32)
    v00 = np.asarray(g1[iy, ix], np.float32)
    v01 = np.asarray(g1[iy, ix + 1], np.float32)
    v10 = np.asarray(g1[iy + 1, ix], np.float32)
    v11 = np.asarray(g1[iy + 1, ix + 1], np.float32)
    ok_c = np.isfinite(v00) & np.isfinite(v01) & np.isfinite(v10) & np.isfinite(v11) & (v00 > 0) & (v01 > 0) & (v10 > 0) & (v11 > 0)
    val = (1.0 - dy) * ((1.0 - dx) * v00 + dx * v01) + dy * ((1.0 - dx) * v10 + dx * v11)
    sat[v] = np.where(ok_c, val, np.float32(0.0))
    return sat


def render_sat_photoview(r, pl, cy, cx, pad=96, _proj=None):
    """Project 1m satellite gray1 into raw 320x256 camera perspective (padded by pad px)."""
    g1 = pl.g1
    if g1 is None:
        return None
    ok, dEg, dNg = _precomp_proj(r, pl.grid, pad) if _proj is None else _proj
    mx = (cx + dEg).astype(np.float32)
    my = (cy - dNg).astype(np.float32)
    valid = ok & np.isfinite(mx) & np.isfinite(my) & (mx >= 0) & (mx < g1.shape[1] - 1) & (my >= 0) & (my < g1.shape[0] - 1)
    if valid.mean() < 0.3 or not valid.any():
        return None
    x0, x1 = max(0, int(mx[valid].min()) - 2), min(g1.shape[1], int(mx[valid].max()) + 3)
    y0, y1 = max(0, int(my[valid].min()) - 2), min(g1.shape[0], int(my[valid].max()) + 3)
    if (y1 - y0) * (x1 - x0) <= PV_BOX_CAP:
        sat = cv2.remap(np.asarray(g1[y0:y1, x0:x1], np.float32), mx - x0, my - y0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        sat = _sample_bilinear(g1, mx, my, valid)
    sat_v = valid & np.isfinite(sat) & (sat > 0)
    if sat_v.mean() < 0.3:
        return None
    lo, hi = np.percentile(sat[sat_v], [1, 99])
    u8 = np.clip((sat - lo) / (hi - lo + 1e-6), 0, 1)
    u8 = np.where(sat_v, u8, float(u8[sat_v].mean()))
    return _CL.apply((u8 * 255).astype(np.uint8)), mx, my


def _homography_ok(H_mat, p0_inl, w=320, h=256):
    """Reject folded, mirrored, wildly scaled/rotated, or collinear 1D homographies before PnP."""
    if w <= 0 or h <= 0 or H_mat is None or np.asarray(H_mat).shape != (3, 3) or len(p0_inl) < 4:
        return False
    H = np.asarray(H_mat, dtype=np.float64)
    if abs(H[2, 2]) <= 1e-6:
        return False
    H = H / H[2, 2]
    C0 = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64)
    denom = H[2, 0] * C0[:, 0] + H[2, 1] * C0[:, 1] + 1.0
    if not np.all(denom > 1e-3):
        return False
    Q = np.stack(
        [(H[0, 0] * C0[:, 0] + H[0, 1] * C0[:, 1] + H[0, 2]) / denom,
         (H[1, 0] * C0[:, 0] + H[1, 1] * C0[:, 1] + H[1, 2]) / denom],
        axis=1,
    )
    if not np.all(np.isfinite(Q)):
        return False
    Q32 = Q.astype(np.float32)
    if not np.all(np.isfinite(Q32)):
        return False
    shoelace = 0.5 * float(np.sum(Q[:, 0] * np.roll(Q[:, 1], -1) - np.roll(Q[:, 0], -1) * Q[:, 1]))
    if shoelace <= 0.0 or not cv2.isContourConvex(Q32):
        return False
    scale = math.sqrt(shoelace / (w * h))
    if not (0.60 <= scale <= 1.60):
        return False
    ratios = (
        np.hypot(*(Q[1] - Q[0])) / w,
        np.hypot(*(Q[2] - Q[3])) / w,
        np.hypot(*(Q[3] - Q[0])) / h,
        np.hypot(*(Q[2] - Q[1])) / h,
    )
    if any(not (0.45 <= rt <= 2.00) for rt in ratios):
        return False
    left_mid = 0.5 * (Q[0] + Q[3])
    right_mid = 0.5 * (Q[1] + Q[2])
    if abs(math.degrees(math.atan2(right_mid[1] - left_mid[1], right_mid[0] - left_mid[0]))) > 20.0:
        return False
    pts = np.asarray(p0_inl[:, :2], dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return False
    eigs = np.linalg.eigvalsh(np.cov(pts.T))
    return bool(np.all(np.isfinite(eigs)) and float(eigs.min()) >= 4.0)


def photoview_pnp(r, u, v, map_x, map_y, return_meta=False):
    """Direct 3D PnP in raw camera pixels (IMU pitch/roll locked)."""
    K = np.array([[r["cam_fx"], 0, r["cam_cx"]], [0, r["cam_fy"], r["cam_cy"]], [0, 0, 1]], dtype=np.float64)
    dist = np.array([r["cam_k1"], r["cam_k2"], r["cam_p1"], r["cam_p2"], r["cam_k3"]], dtype=np.float64)
    obj = np.c_[map_x, map_y, np.zeros(len(map_x))].astype(np.float64)
    img = np.c_[u, v].astype(np.float64)
    o0 = obj.mean(0)
    obj_c = obj - o0
    M_ned = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float64)

    def resid(q):
        Rwc = M_ned @ G.rot(r["yaw"] + q[0], r["pitch"], r["roll"]) @ G.R_CB
        C_cam = q[-3:]
        return (cv2.projectPoints(obj_c, cv2.Rodrigues(Rwc.T)[0], -Rwc.T @ C_cam, K, dist)[0][:, 0] - img).ravel()

    sol = least_squares(resid, np.r_[0.0, obj_c[:, 0].mean(), obj_c[:, 1].mean(), -r["alt"]], loss="soft_l1", f_scale=2.0, max_nfev=80)
    C_cam = sol.x[-3:] + o0
    if C_cam[2] >= 0:
        return None
    if return_meta:
        dyaw = (float(sol.x[0]) + 180.0) % 360.0 - 180.0
        med_rms = float(np.median(np.hypot(sol.fun[0::2], sol.fun[1::2])))
        return (float(C_cam[1]), float(C_cam[0]), float(-C_cam[2]), dyaw, med_rms)
    return (float(C_cam[1]), float(C_cam[0]), float(-C_cam[2]))


def run(pl, wx, path, r, cands, stage_o, late):
    """-> (lat, lon, conf, 'photoview') or None (Ashutosh's run_photoview on the given candidates)."""
    # Metadata angles run 0-360 deg (355 deg = -5 deg): wrap to (-180, 180] first, as Ashutosh's run_photoview does.  Without the wrap
    # nearly every frame counted as tilted (Pokhran 427 / 500 instead of 185, Dahisar 431 instead of 198).
    wrap = lambda a: (float(a) + 180.0) % 360.0 - 180.0
    tilt = float(np.hypot(wrap(r["pitch"]), wrap(r["roll"])))
    if not (stage_o == "none" or tilt >= 10.0) or not cands: return None
    # Out of time already (the frame was answered no_match at T_LIMIT and the harness has removed its image): stop here instead of
    # rendering and matching for nothing (Jetson fm500b: 12 frames failed reading the removed image).
    if late(): return None
    # Shift limit from the candidate: 64 m (Ashutosh); FALCON_PV_SHIFT_G=1 scales it with the search grid as croc-mogger does,
    # max(64, 32 * grid step) m = 64 m on the 2 / 4 m grids, 128 m on the 8 m grid (C.stage2_margin).
    shift = float(C.stage2_margin(pl.info.get("grid") or 2)) if C.PV_SHIFT_G else 64.0
    th_raw = G.load_thermal(path)
    th_u8 = _CL.apply((np.clip(th_raw, 0, 1) * 255).astype(np.uint8))
    from . import pipeline as PL
    if C.CACHE_MODE == "tiered":
        PL.ensure_mem_headroom(C.FREE_FLOOR_STAGE2)
    proj = _precomp_proj(r, pl.grid, pad=96)
    split = hasattr(wx, "preprocess_image") and hasattr(wx, "match_images")
    if split:
        t0 = None
        for t in range(2):
            try:
                t0, s0, mask0, _, _ = wx.preprocess_image(th_u8, wx.device, resize=wx.img0_size, df=wx.df, padding=wx.padding)
                break
            except RuntimeError as e:
                if t == 0 and CM.gpu_oom(e):
                    CM.flush_gpu(); PL.reclaim(force=True)
                else:
                    return None
    ac_on = (C.XOFTR_FP16 or C.XOFTR_HALF) and torch.cuda.is_available()
    hits = []
    for c in cands[:5]:
        if late(): break
        pv = render_sat_photoview(r, pl, c["y"], c["x"], pad=96, _proj=proj)
        if pv is None: continue
        sat_u8, mx, my = pv
        p0 = p1 = None
        for t in range(2):
            try:
                if split:
                    t1, s1, mask1, _, _ = wx.preprocess_image(sat_u8, wx.device, resize=wx.img1_size, df=wx.df, padding=wx.padding)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=ac_on):
                        mkpts0, mkpts1, _, _ = wx.match_images(t0, t1, mask0, mask1)
                    p0, p1 = np.asarray(mkpts0 * s0, np.float32), np.asarray(mkpts1 * s1, np.float32)
                else:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=ac_on):
                        d = wx.from_cv_imgs(th_u8, sat_u8)
                    p0, p1 = np.asarray(d["mkpts0"], np.float32), np.asarray(d["mkpts1"], np.float32)
                break
            except RuntimeError as e:
                if not CM.gpu_oom(e): raise
                CM.flush_gpu(); PL.reclaim(force=True)
                p0 = p1 = None
        if p0 is None or len(p0) < 12: continue
        H_mat, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 4.0)
        if H_mat is None or int(inl.sum()) < 20: continue
        inl = inl.ravel().astype(bool)
        if not _homography_ok(H_mat, p0[inl], w=th_u8.shape[1], h=th_u8.shape[0]): continue
        res_pnp = photoview_pnp(r, p0[inl, 0], p0[inl, 1], PP.bilinear(mx, p1[inl, 1], p1[inl, 0]), PP.bilinear(my, p1[inl, 1], p1[inl, 0]), return_meta=True)
        if res_pnp is None: continue
        py, px, hh, dyaw, med_rms = res_pnp
        if abs(dyaw) > C.PV_MAX_DYAW or med_rms > C.PV_MAX_RMS: continue
        if 0.75 <= hh / r["alt"] <= 1.35 and np.hypot(py - c["y"], px - c["x"]) <= shift: hits.append((int(inl.sum()), py, px))
    if not hits: return None
    hits.sort(reverse=True); b = hits[0]
    far = max([h_[0] for h_ in hits[1:] if np.hypot(h_[1] - b[1], h_[2] - b[2]) > 50.0], default=0)
    if b[0] >= 1.7 * far and (stage_o == "none" or b[0] >= 25):
        return (*pl.grid.latlon(b[1], b[2]), min(1.0, b[0] / 100.0), "photoview")
    return None
