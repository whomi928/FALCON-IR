"""MIND verifier (research pokhran/code/pan_mind.py, grid g = the frame's search grid) for frames the matcher and LK leave unanswered (CPU; numpy + opencv).  MIND (Heinrich et al., Medical Image
Analysis 2012) describes each pixel by how similar it is to its 8 neighbours, so it survives a change of sensor.  Masked NCC of
template and map descriptors at 2 m, +-12 m shift, on each top-10 candidate; margin = best candidate minus the best candidate
> 50 m away; answer if margin >= TAU.  TAU was fitted on Thermal-UAV frames on a simulated PAN map, never on d1."""
import numpy as np
import cv2
from scipy.fft import irfft2, next_fast_len, rfft2

TAU = 0.044949260310449636; P_, PAD = 6, 20; W_ = 4
import os
FAST_FFT = os.environ.get("FALCON_MIND_FAST_FFT", "1") == "1"   # GPU path: FFT sizes rounded up to 2-3-5-7-smooth (as the CPU path); same correlation up to rounding


def fill(a, m, s=16):
    """No-data pixels get the blurred valid neighbourhood.  The blur (radius 64 px at s = 16) is computed only on the bounding box of
    the no-data pixels plus 72 px (clipped at the edges, where the border rule is the same), so the result equals the full-image
    blur; a crop with no no-data pixels is returned as is."""
    if m.all(): return a.astype(np.float32)
    ys, xs = np.nonzero(~m); E = 72; y0, y1, x0, x1 = max(ys.min() - E, 0), min(ys.max() + 1 + E, a.shape[0]), max(xs.min() - E, 0), min(xs.max() + 1 + E, a.shape[1])
    aa, mm = a[y0:y1, x0:x1].astype(np.float32), m[y0:y1, x0:x1]; fm = mm.astype(np.float32)
    bl = cv2.GaussianBlur(aa * fm, (0, 0), s) / np.maximum(cv2.GaussianBlur(fm, (0, 0), s), 1e-3)
    out = a.astype(np.float32).copy(); out[y0:y1, x0:x1] = np.where(mm, aa, bl); return out


def down(a, g=2): return cv2.resize(a, (a.shape[1] // g, a.shape[0] // g), interpolation=cv2.INTER_AREA)


def mind(a):
    out = []
    for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2), (0, -2), (-2, 0), (-2, -2), (-2, 2)):
        d = (a - np.roll(a, (dy, dx), (0, 1))) ** 2; out.append(cv2.GaussianBlur(d, (0, 0), 1.0))
    D = np.stack(out); v = D.mean(0, keepdims=True) + 1e-6; v = np.maximum(v, 1e-3 * np.mean(v)); M = np.exp(-D / v); return M / (M.max(0, keepdims=True) + 1e-6)


def ncc(T, mk, S):
    """Masked multi-channel NCC of T over every shift in S (C x h x w, C x (h+2P) x (w+2P))."""
    h, w = mk.shape; Hh, Ww = S.shape[1:]; fs = (next_fast_len(Hh, True), next_fast_len(Ww, True)); n = mk.sum(); M = rfft2(mk.astype(np.float64), fs, workers=W_); num = 0; den = 0                 # no padding by h, w: only placements inside S are read, so nothing wraps
    for c in range(T.shape[0]):
        t = (T[c] - T[c][mk].mean()) * mk; s = S[c].astype(np.float64); Fs = rfft2(s, fs, workers=W_); Fss = rfft2(s * s, fs, workers=W_)
        g = lambda F: irfft2(F, fs, workers=W_)[:Hh - h + 1, :Ww - w + 1]
        num = num + g(Fs * np.conj(rfft2(t, fs, workers=W_))); ls = g(Fs * np.conj(M)); den = den + (g(Fss * np.conj(M)) - ls ** 2 / n)
    return num / (np.sqrt(np.maximum(den, 1e-9)) * np.sqrt(sum((((T[c] - T[c][mk].mean()) * mk) ** 2).sum() for c in range(T.shape[0]))) + 1e-9)


def crop_raw(G1, V1, y0, x0, h, w):
    """crop() in the map's own dtype (float16 at 1 m): for the GPU path, which casts on the GPU (the same float32 values)."""
    Y0, X0 = max(y0, 0), max(x0, 0); Y1, X1 = min(y0 + h, G1.shape[0]), min(x0 + w, G1.shape[1]); a = np.zeros((h, w), G1.dtype); b = np.zeros((h, w), bool)
    if Y1 > Y0 and X1 > X0: a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = np.asarray(G1[Y0:Y1, X0:X1]); b[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = np.asarray(V1[Y0:Y1, X0:X1])
    return a, b


def crop(G1, V1, y0, x0, h, w):
    Y0, X0 = max(y0, 0), max(x0, 0); Y1, X1 = min(y0 + h, G1.shape[0]), min(x0 + w, G1.shape[1]); a = np.zeros((h, w), np.float32); b = np.zeros((h, w), bool)
    if Y1 > Y0 and X1 > X0: a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = np.asarray(G1[Y0:Y1, X0:X1]); b[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = np.asarray(V1[Y0:Y1, X0:X1])
    return a, b


def verify(G1, V1, f, cands, g=2, stop=None):
    """Frame f (o1, m1, a1), candidates [{y, x}].  -> (margin, (y, x) answer) or (None, None).  g = grid in metres (2 as fitted;
    4 / 8 for frames searched on those grids, shift range kept at +-12 m)."""
    P = P_ * 2 // g; s1 = f.get("s1", 1); b = g // s1; ek = 17 // s1 + (17 // s1 + 1) % 2       # s1: ground size of o1 and of G1 / V1; b: block to g
    o, m = f["o1"].astype(np.float32), f["m1"]; h, w = m.shape; h -= h % b; w -= w % b; o, m = o[:h, :w], m[:h, :w]
    Tt = down(fill(o, m, 16 / s1), b) if b > 1 else fill(o, m, 16 / s1); mt = cv2.erode(m.astype(np.uint8), np.ones((ek, ek)))[::b, ::b][:Tt.shape[0], :Tt.shape[1]].astype(bool); D = mind(Tt); q = np.full(len(cands), -np.inf); sh = np.zeros((len(cands), 2))
    for k, c in enumerate(cands):
        if stop is not None and stop(): return None, None
        y0 = int(round((c["y"] - f["a1"][0]) / s1)); x0 = int(round((c["x"] - f["a1"][1]) / s1)); M = b * (P + PAD); S, vs = crop(G1, V1, y0 - M, x0 - M, h + 2 * M, w + 2 * M)
        if vs[M:-M, M:-M].mean() < 0.9: continue
        Sf = fill(S, vs, 16 / s1); r = ncc(D, mt, mind(down(Sf, b) if b > 1 else Sf)[:, PAD:-PAD, PAD:-PAD]); iy, ix = np.unravel_index(np.argmax(r), r.shape); q[k] = r[iy, ix]; sh[k] = ((iy - P) * g, (ix - P) * g)
    if not np.isfinite(q).any(): return None, None
    pos = np.array([(c["y"], c["x"]) for c in cands], float); k = int(q.argmax()); far = [q[j] for j in range(len(q)) if j != k and np.hypot(*(pos[j] - pos[k])) > 50 and np.isfinite(q[j])]
    return q[k] - (max(far) if far else q[np.isfinite(q)].min()), tuple(pos[k] + sh[k])


# ---------------------------------------------------------------------- GPU version (jashan, eb6d8e7; grid g and OpenCV's blur reach)
def _gauss_t(x, s):
    """cv2.GaussianBlur(x, (0, 0), s) on (C, H, W): radius 4 s (OpenCV's float32 kernel), border reflect-101."""
    import torch, torch.nn.functional as F_
    if x.shape[-1] < 2 or x.shape[-2] < 2: raise ValueError("tensor smaller than 2 px in _gauss_t")
    r = int(round(4 * s)); k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / s) ** 2); k = (k / k.sum()).to(x.dtype); C_ = x.shape[0]
    y = x[None]
    while r > 0:                                                                             # reflect-101 needs pad < size: pad in steps
        st = min(r, y.shape[-1] - 1, y.shape[-2] - 1); y = F_.pad(y, (st, st, st, st), mode="reflect"); r -= st
    r = (len(k) - 1) // 2
    y = F_.conv2d(y, k.view(1, 1, 1, -1).expand(C_, 1, 1, -1), groups=C_); return F_.conv2d(y, k.view(1, 1, -1, 1).expand(C_, 1, -1, 1), groups=C_)[0]


def _pool_masked_t(a, m, b):
    """Masked b x b average pooling of (a, m) onto the target grid before _fill_t; sanitizes invalid/non-finite pixels."""
    import torch, torch.nn.functional as F_
    assert b >= 1
    m_b = m.bool() & torch.isfinite(a)
    if b == 1: return torch.where(m_b, a, 0.0), m_b
    h, w = a.shape[0] - a.shape[0] % b, a.shape[1] - a.shape[1] % b
    if h < b or w < b: return a[:0, :0], m_b[:0, :0]
    m_sub = m_b[:h, :w]; m_f = m_sub.float(); a_clean = torch.where(m_sub, a[:h, :w], 0.0)
    cnt = F_.avg_pool2d(m_f[None, None], b)[0, 0]
    return F_.avg_pool2d(a_clean[None, None], b)[0, 0] / cnt.clamp(min=1e-6), cnt >= 0.5


def _fill_t(a, m, s=16):
    import torch
    if bool(m.all()): return a
    fm = m.float(); return torch.where(m, a, _gauss_t((a * fm)[None], s)[0] / _gauss_t(fm[None], s)[0].clamp(min=1e-3))


def _mind_t(a):
    import torch
    D = torch.stack([(a - torch.roll(a, sh, (0, 1))) ** 2 for sh in ((0, 2), (2, 0), (2, 2), (2, -2), (0, -2), (-2, 0), (-2, -2), (-2, 2))]); D = _gauss_t(D, 1.0)
    v = D.mean(0, keepdim=True) + 1e-6; v = torch.maximum(v, 1e-3 * v.mean()); M = torch.exp(-D / v); return M / (M.amax(0, keepdim=True) + 1e-6)


def verify_gpu(G1, V1, f, cands, g=2, stop=None):
    """verify() on the GPU (downsample first onto grid g before _fill_t).  Falls back to verify() without CUDA."""
    import torch
    if not torch.cuda.is_available(): return verify(G1, V1, f, cands, g, stop)
    if (stop is not None and stop()) or not cands: return None, None
    dv = "cuda"; P = P_ * 2 // g; s1 = f.get("s1", 1); b = g // s1; ek = 17 // s1 + (17 // s1 + 1) % 2
    o, m = f["o1"].astype(np.float32), f["m1"]; h, w = m.shape; h -= h % b; w -= w % b
    if h < 2 * b or w < 2 * b: return None, None
    o, m = o[:h, :w], m[:h, :w]
    with torch.no_grad():
        o_g, m_g = _pool_masked_t(torch.from_numpy(o).to(dv), torch.from_numpy(m).to(dv), b)
        Tt = _fill_t(o_g, m_g, 16.0 / g)
        mt = cv2.erode(m.astype(np.uint8), np.ones((ek, ek)))[::b, ::b][:Tt.shape[0], :Tt.shape[1]].astype(bool); mk = torch.from_numpy(mt.astype(np.float32)).to(dv); n = mk.sum()
        if float(n) < 1.0: return None, None
        D = _mind_t(Tt); Tc = (D - (D * mk).sum((1, 2), keepdim=True) / n) * mk; nT = Tc.pow(2).sum().sqrt(); th, tw = mk.shape
        q = np.full(len(cands), -np.inf); sh = np.zeros((len(cands), 2)); spec = {}            # template spectra, per FFT size (one per frame)
        for k, c in enumerate(cands):
            if stop is not None and stop(): return None, None
            y0 = int(round((c["y"] - f["a1"][0]) / s1)); x0 = int(round((c["x"] - f["a1"][1]) / s1)); M = b * (P + PAD); S, vs = crop_raw(G1, V1, y0 - M, x0 - M, h + 2 * M, w + 2 * M)
            if S.size == 0 or not (vs[M:-M, M:-M].mean() >= 0.9): continue
            St, vst = _pool_masked_t(torch.from_numpy(S).to(dv).float(), torch.from_numpy(vs).to(dv), b)
            if St.shape[0] < 2 * PAD + th or St.shape[1] < 2 * PAD + tw or St.shape[0] < 2 or St.shape[1] < 2: continue
            Sm = _mind_t(_fill_t(St, vst, 16.0 / g))[:, PAD:-PAD, PAD:-PAD]; Hh, Ww = Sm.shape[1:]
            fs = (next_fast_len(Hh, True), next_fast_len(Ww, True)) if FAST_FFT else (Hh, Ww)      # >= (Hh, Ww): only placements inside Sm are read, nothing wraps
            if fs not in spec: spec[fs] = (torch.conj(torch.fft.rfft2(mk, s=fs)), torch.conj(torch.fft.rfft2(Tc, s=fs)))
            Mf, FT = spec[fs]
            gi = lambda F: torch.fft.irfft2(F, s=fs)[..., :Hh - th + 1, :Ww - tw + 1]; Fs = torch.fft.rfft2(Sm, s=fs)
            num = gi((Fs * FT).sum(0)); ls = gi(Fs * Mf); den = (gi(torch.fft.rfft2(Sm * Sm, s=fs) * Mf) - ls ** 2 / n).sum(0)
            r = num / (den.clamp(min=1e-9).sqrt() * nT + 1e-9); j = int(torch.argmax(r)); iy, ix = divmod(j, r.shape[1]); q[k] = float(r[iy, ix]); sh[k] = ((iy - P) * g, (ix - P) * g)
    if not np.isfinite(q).any(): return None, None
    pos = np.array([(c["y"], c["x"]) for c in cands], float); k = int(q.argmax()); far = [q[j] for j in range(len(q)) if j != k and np.hypot(*(pos[j] - pos[k])) > 50 and np.isfinite(q[j])]
    return q[k] - (max(far) if far else q[np.isfinite(q)].min()), tuple(pos[k] + sh[k])
