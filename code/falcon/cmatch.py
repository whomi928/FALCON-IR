"""Matching and verification of the croc pipeline (branch croc, eval_cnx14_final_pipeline.py: prep_thermal_stage2,
match_candidate_loftr_masked, match_candidate_xoftr, accept_scan, eval_mind_verifier), on the package's map files and matchers:
- crop of the 1 m map = template + 64 m each side; both images stretched to 8 bit (1st-99th percentile), CLAHE (2.0, 8 x 8), resized
  so the crop's long side is 640 px; matches inside the template footprint kept; RANSAC similarity (5 m); gate on scale, rotation,
  shift <= 64 m.
- LoFTR (fine-tuned below 150 m, MINIMA from 150 m) with footprint / map-validity coarse masks, through the package's TensorRT front
  (fp16 with fp32 attention and matching); croc runs it in fp32 torch.  XoFTR (croc's fine-tuned weights) in torch, fp32 by default.
- MIND-SSC verifier at 256 px on a candidate's crop."""
import os, sys, types
import numpy as np
import cv2
import torch
import torch.nn.functional as Fn
from . import config as C

_CL = cv2.createCLAHE(clipLimit=C.CLAHE[0], tileGridSize=(C.CLAHE[1], C.CLAHE[1]))


def to_u8(a, mask=None):
    """croc's to_u8: 1st-99th percentile stretch (on at most 250k pixels), outside the mask the mean."""
    v = a[mask] if mask is not None else a[np.isfinite(a)]
    if len(v) == 0: return np.zeros(a.shape, np.uint8)
    vp = v if len(v) <= 250000 else v[::max(1, len(v) // 250000)]
    lo, hi = np.percentile(vp, [1, 99]); u = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    if mask is not None: u = np.where(mask, u, float(u[mask].mean()) if mask.any() else 0.5)
    return (u * 255).astype(np.uint8)


def load():
    """-> dict(minima=..., ft=..., xoftr=...) MINIMA DataIOWrapper objects (LoFTR ones with the TensorRT front)."""
    np.float = float
    import kornia.utils
    sys.modules["kornia.utils.grid"] = types.SimpleNamespace(create_meshgrid=kornia.utils.create_meshgrid)
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MINIMA"); sys.path.insert(0, root); here = os.getcwd(); os.chdir(root)
    _l = torch.load; torch.load = lambda *a, **k: _l(*a, **{"map_location": "cpu", **k, "weights_only": False})
    try:
        import load_model as L
        import third_party.LoFTR_minima.src.loftr.utils.coarse_matching as CM
        CM.mask_border_with_padding = lambda m, bd, v, p0, p1: CM.mask_border(m, bd, v)       # masks are not bottom-right padding
        wm = L.load_loftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{C.M_MINIMA}", thr=C.MINIMA_THR))
        wf = L.load_loftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{C.M_FT}", thr=C.FT_THR))
        xc = (lambda n: n.replace(".ckpt", "_fp16.ckpt")) if C.XOFTR_HALF else (lambda n: n)   # Shaurya's fp16 copies (the same weights rounded)
        wx = L.load_xoftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{xc(C.M_XOFTR)}", match_threshold=C.XOFTR_THR, fine_threshold=C.XOFTR_FINE))
        wxh = L.load_xoftr(types.SimpleNamespace(ckpt=f"{C.MODELS}/{xc(C.M_XOFTR_HI)}", match_threshold=C.XOFTR_THR, fine_threshold=C.XOFTR_FINE))
    finally: torch.load = _l; os.chdir(here)
    from . import trt_loftr as TR
    for w, nm in ((wm, "minima"), (wf, "loftr_ft")):
        w.img0_size = w.img1_size = None; TR.install(w.model, nm); fp32_islands(w.model)
    for w in (wx, wxh):
        w.img0_size = w.img1_size = None
        if C.XOFTR_HALF:                                                  # XoFTR fully in fp16 (as shaurya's PRECISION=half): half the weights and activations
            w.model.half()
            def _cast(mod, args):
                for k in ("image0", "image1"):
                    if k in args[0]: args[0][k] = args[0][k].half()
            w.model.register_forward_pre_hook(_cast)
    _warmup_xoftr([wx, wxh])
    return dict(minima=wm, ft=wf, xoftr=wx, xoftr_hi=wxh)


def _warmup_imgs():
    """Return deterministic synthetic textured (256, 320) & (448, 512) uint8 arrays for XoFTR startup warmup."""
    yy, xx = np.mgrid[0:448, 0:512].astype(np.float32)
    pat = 127.0 + 60.0 * np.sin(xx / 6.0) * np.cos(yy / 7.0) + 40.0 * (((xx // 16 + yy // 16) % 2) * 2 - 1)
    im1 = np.clip(pat, 0, 255).astype(np.uint8)
    im0 = im1[96:352, 96:416].copy()
    return im0, im1


def _warmup_xoftr(models):
    """Warm up XoFTR CUDA kernels once at startup so the first real frame pays zero JIT cost."""
    if not torch.cuda.is_available(): return
    flush_gpu()
    im0, im1 = _warmup_imgs()
    for w in models:
        if not str(getattr(w, "device", "")).startswith("cuda"): continue
        try:
            t0, s0, mask0, _, _ = w.preprocess_image(im0, w.device, resize=w.img0_size, df=w.df, padding=w.padding)
            t1, s1, mask1, _, _ = w.preprocess_image(im1, w.device, resize=w.img1_size, df=w.df, padding=w.padding)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(C.XOFTR_FP16 or C.XOFTR_HALF)):
                w.match_images(t0, t1, mask0, mask1)
        except RuntimeError as e:
            if not gpu_oom(e): raise
            print(f"cmatch warmup skipped on OOM: {e}", file=sys.stderr, flush=True)
        flush_gpu()


def prep(o1, m1, margin=None, s1=1):
    """Per frame: the template side, the same for every candidate (croc prep_thermal_stage2)."""
    assert s1 in (1, 2)
    mg = int(margin or C.MARGIN) // s1; h, w = m1.shape; H, W = h + 2 * mg, w + 2 * mg; s = C.LONG / max(H, W)
    rs = lambda a, it=cv2.INTER_AREA: cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=it)
    return dict(H=H, W=W, mg=mg, s=s, s1=s1, rs=rs, th=_CL.apply(rs(to_u8(o1, m1))), mk=rs(m1.astype(np.uint8), cv2.INTER_NEAREST), cache={})


def _crop(g1, a1, c, P, fill):
    mg, s1 = P["mg"], P["s1"]; y0 = int(round((c["y"] - a1[0]) / s1)) - mg; x0 = int(round((c["x"] - a1[1]) / s1)) - mg; H, W = P["H"], P["W"]
    a0, b0, a1_, b1 = max(0, y0), max(0, x0), min(g1.shape[0], y0 + H), min(g1.shape[1], x0 + W)
    if a1_ <= a0 or b1 <= b0: return None
    crop = np.zeros((H, W), np.float32); crop[a0 - y0:a1_ - y0, b0 - x0:b1 - x0] = g1[a0:a1_, b0:b1]; vc = crop > 0
    if vc.mean() < 0.3: return None
    if fill: crop = np.where(vc, crop, crop[vc].mean())
    return crop, vc, y0, x0


def _coarse(mask, shape, dev):
    m = cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return (Fn.avg_pool2d(torch.from_numpy(m)[None, None], 8)[0, 0] >= C.COV).to(dev)[None]


def _fit(p0, p1, P, y0, x0, a1, c, gate):
    mk = P["mk"]; s = P["s"]; s1 = P["s1"]
    if len(p0):
        keep = mk[np.clip(p0[:, 1].astype(int), 0, mk.shape[0] - 1), np.clip(p0[:, 0].astype(int), 0, mk.shape[1] - 1)] > 0; p0, p1 = p0[keep], p1[keep]
    out = dict(n=int(len(p0)), inliers=0, ok=False)
    if len(p0) >= 3:
        A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=max(C.RANSAC_M * s / s1, C.RANSAC_FLOOR), maxIters=5000, confidence=0.999)
        if A is not None:
            d = A @ np.array([a1[1] / s1 * s, a1[0] / s1 * s, 1.0]); sc = float(np.hypot(A[0, 0], A[1, 0])); rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
            y, x, n = float((y0 + d[1] / s) * s1), float((x0 + d[0] / s) * s1), int(inl.sum())
            ok = n > 0 and gate[0] <= sc <= gate[1] and abs(rot) <= gate[2] and np.hypot(y - c["y"], x - c["x"]) <= max(gate[3], P["mg"] * s1)
            out.update(inliers=n, y=y, x=x, scale=sc, rot=rot, ok=bool(ok))
            if ok: out["raw"] = dict(p0=p0, p1=p1, inl=inl.ravel().astype(bool), s=s, y0=y0, x0=x0, s1=s1)   # for the pose polish
    return out


def match_loftr(w, g1, a1, c, P, fp16):
    """croc match_candidate_loftr_masked (use_lmask=True)."""
    cr = _crop(g1, a1, c, P, fill=True)
    if cr is None: return dict(n=0, inliers=0, ok=False)
    crop, vc, y0, x0 = cr; rs = P["rs"]; sat = _CL.apply(rs(to_u8(crop, vc))); vk = rs(vc.astype(np.uint8), cv2.INTER_NEAREST); dev = w.device
    key = id(w)
    if key not in P["cache"]:
        t0, s0, _, _, _ = w.preprocess_image(P["th"], dev, resize=None, df=8, padding=False); P["cache"][key] = (t0, s0, _coarse(P["mk"] > 0, t0.shape[-2:], dev))
    t0, s0, ma = P["cache"][key]
    t1, s1, _, _, _ = w.preprocess_image(sat, dev, resize=None, df=8, padding=False); mb = _coarse(vk > 0, t1.shape[-2:], dev)
    if not ma.any() or not mb.any(): return dict(n=0, inliers=0, ok=False)
    batch = dict(image0=t0, image1=t1, mask0=ma, mask1=mb)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16 and torch.cuda.is_available()): w.model(batch)
    p0 = batch["mkpts0_f"].float().cpu().numpy() * s0; p1 = batch["mkpts1_f"].float().cpu().numpy() * s1
    return _fit(p0, p1, P, y0, x0, a1, c, C.LOFTR_GATE)


def match_xoftr(w, g1, a1, c, P):
    """croc match_candidate_xoftr (caches template preprocessing across candidates)."""
    cr = _crop(g1, a1, c, P, fill=False)
    if cr is None: return dict(n=0, inliers=0, ok=False)
    crop, vc, y0, x0 = cr; sat = _CL.apply(P["rs"](to_u8(crop, vc))); dev = w.device; key = id(w)
    if key not in P["cache"]:
        t0, s0, mask0, _, _ = w.preprocess_image(P["th"], dev, resize=w.img0_size, df=w.df, padding=w.padding)
        P["cache"][key] = (t0, s0, mask0)
    t0, s0, mask0 = P["cache"][key]
    t1, s1_img, mask1, _, _ = w.preprocess_image(sat, dev, resize=w.img1_size, df=w.df, padding=w.padding)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=(C.XOFTR_FP16 or C.XOFTR_HALF) and torch.cuda.is_available()):
        mkpts0, mkpts1, _, _ = w.match_images(t0, t1, mask0, mask1)
    return _fit(np.asarray(mkpts0 * s0, np.float32), np.asarray(mkpts1 * s1_img, np.float32), P, y0, x0, a1, c, C.XOFTR_GATE)


def cand_gaps(cands, std):
    """croc compute_cand_gaps: per candidate, (search NCC - best search NCC of the candidates > 50 m away) / std of the score map
    (the lowest NCC when none is that far)."""
    v = [c.get("ncc_search", c["ncc"]) for c in cands]; lo = min(v) if v else 0.0; d = max(float(std), 1e-6); out = []
    for k, c in enumerate(cands):
        o = [v[j] for j, e in enumerate(cands) if j != k and np.hypot(e["y"] - c["y"], e["x"] - c["x"]) > 50.0]
        out.append((v[k] - (max(o) if o else lo)) / d)
    return out


def accept_rule(res, gaps, rule):
    """croc accept_ft_rule: the passing candidate with the highest w_gap gap + w_inl inliers, if that is >= tau.
    rule["rec"] (Ashutosh's REC, branch ashutosh): inliers count minus 0.5 x the most inliers of a passing candidate > 100 m away."""
    best, bs = None, -1e9
    for r, g in zip(res, gaps):
        if not r["ok"]: continue
        inl = float(r["inliers"])
        if rule.get("rec"):
            riv = max([q["inliers"] for q in res if q is not r and q["ok"] and np.hypot(q["y"] - r["y"], q["x"] - r["x"]) > 100.0], default=0)
            inl = max(0.0, inl - 0.5 * riv)
        s = rule["w"][0] * float(g) + rule["w"][1] * inl
        if s > bs: bs, best = s, r
    if best is not None: best["S"] = bs                                         # the rule score, for the Photo-View ambiguity gate
    return best if best is not None and bs >= rule["tau"] else None


def accept_scan(res, scan, rho):
    """croc accept_scan: the passing candidate with the most inliers, if >= scan and >= rho x the best passing one > 50 m away."""
    v = [r for r in res if r["ok"]]
    if not v: return None
    b = max(v, key=lambda r: r["inliers"]); far = [r["inliers"] for r in v if np.hypot(r["y"] - b["y"], r["x"] - b["x"]) > 50.0]
    return b if b["inliers"] >= scan and b["inliers"] >= rho * max(far, default=0) else None


def gpu_oom(e):
    """A GPU allocation failure: torch's OutOfMemoryError, or on a Jetson the allocator's NVML assert raised on the same path."""
    m = str(e); return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in m or "NVML_SUCCESS" in m or "CUDACachingAllocator" in m


def flush_gpu():
    if torch.cuda.is_available():
        import gc; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()


def safe(fn, c, on_oom=None):
    """One matcher call; on a GPU allocation failure flush the cache and retry once, then give up on this candidate only
    (before: the error ended the whole frame as no_match; 80 of 500 Pokhran frames on the Orin Nano)."""
    for t in range(2):
        try: return fn(c)
        except RuntimeError as e:
            if not gpu_oom(e): raise
            print(f"matcher: GPU allocation failed ({'retry' if t == 0 else 'candidate skipped'})", file=sys.stderr, flush=True); flush_gpu()
            if t == 0 and on_oom is not None: on_oom()
    return dict(n=0, inliers=0, ok=False)


def run_stage(fn, cands, kind, late, rule=None, gaps=None, on_oom=None, min_tries=0, hard_late=None):
    """One matcher over the candidates in order (croc's loop): candidate 0 answers at once if it passes with >= EARLY inliers (with
    a rule: and w_gap gap_0 + w_inl inliers >= tau); else accept_scan, or with a rule accept_rule.  late(): no new candidate once
    true (for k >= min_tries); hard_late(): hard cutoff even for k < min_tries.  -> (answer dict or None, per-candidate results)."""
    early, scan, rho = C.ACCEPT[kind]; res = []
    for k, c in enumerate(cands):
        if hard_late is not None and hard_late(): break
        if late() and k >= min_tries: break
        r = safe(fn, c, on_oom=on_oom); res.append(r)
        e_s, e_n = (rule or {}).get("early", (rule["tau"] if rule else 0.0, early))    # kyla mode: S >= 1.8 and >= 35 inliers
        if k == 0 and r["ok"] and r["inliers"] >= e_n and (rule is None or rule["w"][0] * gaps[0] + rule["w"][1] * r["inliers"] >= e_s):
            if rule is not None: r["S"] = rule["w"][0] * gaps[0] + rule["w"][1] * r["inliers"]
            return r, res
    return (accept_rule(res, gaps, rule) if rule is not None else accept_scan(res, scan, rho)), res


def _mind_ssc(img, msk, r=2):
    B, Ch, H, W = img.shape; sh = [(r, 0), (-r, 0), (0, r), (0, -r), (r, r), (-r, -r)]
    ip = Fn.pad(img, (r, r, r, r), mode="reflect"); mp_ = Fn.pad(msk, (r, r, r, r), mode="constant", value=0); d, m = [], []
    for dy, dx in sh:
        y0, x0 = r + dy, r + dx; d.append((img - ip[:, :, y0:y0 + H, x0:x0 + W]) ** 2); m.append(msk * mp_[:, :, y0:y0 + H, x0:x0 + W])
    dp, mp = torch.cat(d, 1), torch.cat(m, 1); v = (dp * mp).sum(1, keepdim=True) / mp.sum(1, keepdim=True).clamp(min=1.0)
    v = v.clamp(min=float(v.mean().item()) * 0.01 + 1e-4); return torch.exp(-dp / (2.0 * v)) * mp


def mind_verify(g1, o1, m1, a1, c, dev, pad=64, excl=10):
    """croc eval_mind_verifier -> ((y, x) or None, margin = peak - mean away from the peak)."""
    h, w = m1.shape
    if max(h, w) > C.MIND_MAX: return None, 0.0
    y0 = int(round(c["y"] - a1[0])) - pad; x0 = int(round(c["x"] - a1[1])) - pad; H, W = h + 2 * pad, w + 2 * pad
    a0, b0, a1_, b1 = max(0, y0), max(0, x0), min(g1.shape[0], y0 + H), min(g1.shape[1], x0 + W)
    if a1_ <= a0 or b1 <= b0: return None, 0.0
    crop = np.zeros((H, W), np.float32); crop[a0 - y0:a1_ - y0, b0 - x0:b1 - x0] = g1[a0:a1_, b0:b1]; vc = crop > 0
    if vc.mean() < 0.4: return None, 0.0
    s = C.MIND_PX / max(H, W); rs = lambda a, it=cv2.INTER_AREA: cv2.resize(a, (round(a.shape[1] * s), round(a.shape[0] * s)), interpolation=it)
    T = lambda a: torch.from_numpy(a.astype(np.float32))[None, None].to(dev)
    th, mk = T(rs(to_u8(o1, m1)) / 255.0), T((rs(m1.astype(np.uint8), cv2.INTER_NEAREST) > 0)); st, sm = T(rs(to_u8(crop, vc)) / 255.0), T((rs(vc.astype(np.uint8), cv2.INTER_NEAREST) > 0))
    with torch.no_grad():
        mt = Fn.normalize(_mind_ssc(th, mk), p=2, dim=1); ms = Fn.normalize(_mind_ssc(st, sm), p=2, dim=1)
        cn = (Fn.conv2d(ms, mt) / (mt.shape[-2] * mt.shape[-1]))[0, 0].cpu().numpy()
    my, mx = np.unravel_index(np.argmax(cn), cn.shape); peak = cn[my, mx]; bg = cn.copy()
    bg[max(0, my - excl):min(cn.shape[0], my + excl + 1), max(0, mx - excl):min(cn.shape[1], mx + excl + 1)] = np.nan
    b = float(np.nanmean(bg)) if np.isfinite(bg).any() else 0.0
    return (c["y"] + (my - (cn.shape[0] - 1) / 2.0) / s, c["x"] + (mx - (cn.shape[1] - 1) / 2.0) / s), float(peak - b)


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
