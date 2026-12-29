"""1 m matching of one candidate (research season_run.match_full and lmask.match).
150 m and up: MINIMA-LoFTR on the 8-bit template and map crop, matches in the template's grey fill dropped afterwards.
Below 150 m: the fine-tuned LoFTR, with the footprint and the crop's valid area passed as coarse masks (a cell is kept if >= COV of
it is inside), so fill tokens take no part in attention or the dual-softmax.  Then RANSAC similarity (5 m).  Weights in models/,
LoFTR code vendored in code/MINIMA (unchanged; LoFTR's padding-mask border function is swapped for the plain one, as lmask.py)."""
import os, sys, types
import numpy as np
import cv2
import torch
import torch.nn.functional as Fn
from . import config as C

MARGIN, LONG, RANSAC_M = 64, 640, 5.0


def load():
    """-> (run_minima, run_ft_masked)."""
    np.float = float                                    # MINIMA's wrappers still use the removed np.float alias
    import kornia.utils                                  # ...and LoFTR_minima imports a module path kornia has since moved
    sys.modules["kornia.utils.grid"] = types.SimpleNamespace(create_meshgrid=kornia.utils.create_meshgrid)
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MINIMA"); sys.path.insert(0, root); here = os.getcwd(); os.chdir(root)
    _l = torch.load; torch.load = lambda *a, **k: _l(*a, **{"map_location": "cpu", **k, "weights_only": False})   # Lightning checkpoints; the wrapper moves the model to the GPU
    try:
        import load_model as L
        import third_party.LoFTR_minima.src.loftr.utils.coarse_matching as CM
        CM.mask_border_with_padding = lambda m, bd, v, p0, p1: CM.mask_border(m, bd, v)       # masks are not bottom-right padding
        wm = L.load_loftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{C.M_MINIMA}", thr=C.MINIMA_THR)); wf = L.load_loftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{C.M_FT}", thr=C.FT_THR))
    finally: torch.load = _l; os.chdir(here)
    from . import trt_loftr as TR
    for w, nm in ((wm, "minima"), (wf, "loftr_ft")):
        w.img0_size = w.img1_size = None
        TR.install(w.model, nm)                                           # TensorRT front (built here, before READY), torch if it fails
        fp32_islands(w.model)                                             # after the export: the torch tail keeps its fp32 islands
    gpu = torch.cuda.is_available()

    def run_minima(a, b):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=C.MATCH_FP16 and gpu): d = wm.from_cv_imgs(a, b)
        return d["mkpts0"], d["mkpts1"]

    def coarse(mask, shape, dev):
        m = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        return (Fn.avg_pool2d(torch.from_numpy(m)[None, None], 8)[0, 0] >= C.FT_COV).to(dev)[None]

    def run_ft(a, b, ma, mb):
        dev = wf.device
        t0, s0, _, _, _ = wf.preprocess_image(a, dev, resize=None, df=8, padding=False); t1, s1, _, _, _ = wf.preprocess_image(b, dev, resize=None, df=8, padding=False)
        batch = dict(image0=t0, image1=t1, mask0=coarse(ma, t0.shape[-2:], dev), mask1=coarse(mb, t1.shape[-2:], dev))
        if not batch["mask0"].any() or not batch["mask1"].any(): return np.zeros((0, 2)), np.zeros((0, 2))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=C.FT_FP16 and gpu): wf.model(batch)
        return batch["mkpts0_f"].float().cpu().numpy() * s0, batch["mkpts1_f"].float().cpu().numpy() * s1
    return run_minima, run_ft


def fp32_islands(net):
    """Under fp16 autocast, run LoFTR's attention and coarse / fine matching in fp32 (jashan, eb6d8e7): the softmax and the
    dual-softmax confidences are where fp16 loses precision.  A no-op without autocast."""
    for md in net.modules():
        if type(md).__name__ in ("LinearAttention", "CoarseMatching", "FineMatching") and not getattr(md.forward, "_fp32", False):
            def wrap(fn):
                def f(*a, **k):
                    cv = lambda x: x.float() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
                    with torch.autocast("cuda", enabled=False): return fn(*[cv(x) for x in a], **{kk: cv(v) for kk, v in k.items()})
                f._fp32 = True; return f
            md.forward = wrap(md.forward)


def to_u8(a, mask=None):
    v = a[mask] if mask is not None else a
    lo, hi = np.percentile(v, [1, 99]); u = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    if mask is not None: u = np.where(mask, u, u[mask].mean())     # flat grey outside the footprint: no fake edges
    return (u * 255).astype(np.uint8)


def match(runs, g1, v1, f, c, masked):
    """Candidate c ({y, x} map metres) of frame f (o1, m1, a1).  masked: the fine-tuned LoFTR with masks (below 150 m)."""
    o, m = f["o1"], f["m1"]; h, w = m.shape; s1 = f.get("s1", 1); mg = MARGIN // s1                  # s1: ground size (m) of o1 and of g1 / v1 here
    y0 = int(round((c["y"] - f["a1"][0]) / s1)) - mg; x0 = int(round((c["x"] - f["a1"][1]) / s1)) - mg; H, W = h + 2 * mg, w + 2 * mg
    crop = np.zeros((H, W), np.float32); vc = np.zeros((H, W), bool); a0, b0, a1, b1 = max(y0, 0), max(x0, 0), min(y0 + H, g1.shape[0]), min(x0 + W, g1.shape[1])
    if a1 <= a0 or b1 <= b0: return dict(n=0, inliers=0)
    crop[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = g1[a0:a1, b0:b1]; vc[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = v1[a0:a1, b0:b1]
    if vc.mean() < 0.5: return dict(n=0, inliers=0)
    crop = np.where(vc, crop, crop[vc].mean()); s = LONG / max(H, W); rs = lambda a, it=cv2.INTER_AREA: cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=it)
    if "_u8" not in f: f["_u8"] = (rs(to_u8(o, m)), rs(m.astype(np.uint8), cv2.INTER_NEAREST))   # the template side is the same for every candidate
    (th, mk), sat = f["_u8"], rs(to_u8(crop, vc))
    p0, p1 = runs[1](th, sat, mk, rs(vc.astype(np.uint8), cv2.INTER_NEAREST)) if masked else runs[0](th, sat)
    if len(p0): keep = mk[np.clip(p0[:, 1].astype(int), 0, mk.shape[0] - 1), np.clip(p0[:, 0].astype(int), 0, mk.shape[1] - 1)] > 0; p0, p1 = p0[keep], p1[keep]
    out = dict(n=int(len(p0)), inliers=0)
    if len(p0) >= 3:
        A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_M * s / s1, maxIters=5000, confidence=0.999)
        if A is not None:
            d = A @ np.array([f["a1"][1] / s1 * s, f["a1"][0] / s1 * s, 1.0])
            out.update(inliers=int(inl.sum()), y=float((y0 + d[1] / s) * s1), x=float((x0 + d[0] / s) * s1), scale=float(np.hypot(A[0, 0], A[1, 0])), rot=float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))),
                       raw=dict(p0=p0.astype(np.float32), p1=p1.astype(np.float32), inl=inl.ravel().astype(bool), s=s, y0=y0, x0=x0, s1=s1))
    return out
