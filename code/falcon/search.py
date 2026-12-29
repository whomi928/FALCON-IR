"""Fused FFT search (research pokhran/code/fuse_search_cin.py with DYN_WIN=1 GSD4=1 GSD8=1, city1_model.search, abl_cache.peaks).
For each model: masked multi-channel NCC of the template features over every placement in the window, the weight being the
footprint eroded 3 px; placements whose footprint is not on valid map (up to TOL no-data) are -inf.  The two models' maps are
averaged 0.5 / 0.5 and the top-10 peaks are taken with non-maximum suppression.  The map's channels are read and transformed
SEARCH_CH at a time, which changes only the memory, and the map spectra are not kept between frames."""
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from . import config as C


def smooth_even(n):
    n += n % 2
    while True:
        k = n
        for p in (2, 3, 5):
            while k % p == 0: k //= p
        if k == 1: return n
        n += 2


def dyn_win(a, shape, g, Hm, Wm):
    """Window size (rows, cols) in g-m px: the prior radius + margin + the template's largest extent from the drone point, both sides."""
    ext = max(a[0], g * shape[0] - a[0], a[1], g * shape[1] - a[1]); n = smooth_even(int(np.ceil(2 * (C.R_PRIOR + C.W_MARGIN + ext) / g)))
    return min(n, Hm), min(n, Wm)


def tblock(o, m):
    """Template at twice the grid step: 2x2 mean over footprint pixels; a cell is in the footprint if at least half of it is."""
    H_, W_ = max(1, o.shape[0] // 2) * 2, max(1, o.shape[1] // 2) * 2; o, m = o[:H_, :W_], m[:H_, :W_]
    ms = m.reshape(H_ // 2, 2, W_ // 2, 2).astype(np.float32); s_ = (o * m).reshape(H_ // 2, 2, W_ // 2, 2).sum((1, 3)) / np.maximum(ms.sum((1, 3)), 1)
    return s_.astype(np.float32), ms.mean((1, 3)) >= 0.5


def grid_of(m2):
    L = max(m2.shape)
    return 8 if L > 2 * C.TBIG else 4 if L > C.TBIG else 2


class Shared:
    """The parts of a search window that depend only on the template mask and the FFT shape (the same for every tile of one
    fused_ncc call): eroded weight, its spectrum, the mask spectrum.  Built once per call instead of once per tile (same values)."""
    def __init__(self, shape, m, dev):
        H, W = shape; h, w = m.shape; self.shape, self.msum = shape, m.sum()
        self.inv = lambda F_: torch.fft.irfft2(F_, s=shape)[..., :H - h + 1, :W - w + 1]
        self.FM = torch.conj(torch.fft.rfft2(torch.from_numpy(m.astype(np.float32)).to(dev), s=shape))
        self.Wt = torch.from_numpy(binary_erosion(m, iterations=3).astype(np.float32)).to(dev); self.n = self.Wt.sum()
        self.FW = torch.conj(torch.fft.rfft2(self.Wt, s=shape))


class Window:
    """Everything of one frame's search window that does not depend on the model: placement validity, weight spectrum."""
    def __init__(self, valid, wy, wx, shape, m, tol, dev, sh=None):
        sh = sh or Shared(shape, m, dev)
        self.wy, self.wx, self.shape, self.dev = wy, wx, shape, dev; H, W = shape
        self.inv, self.Wt, self.n, self.FW = sh.inv, sh.Wt, sh.n, sh.FW
        va = torch.from_numpy(np.ascontiguousarray(valid[wy:wy + H, wx:wx + W])).to(dev).float()          # bool on the GPU, then float (exact)
        self.ok = self.inv(torch.fft.rfft2(va) * sh.FM) > (1 - tol) * sh.msum - 0.5; del va

    @torch.no_grad()
    def ncc(self, Fm, Ft):
        """Fm: map features (C, Hm, Wm) memmap; Ft: template features (C, h, w) on dev.  -> NCC map, -inf where not valid."""
        H, W = self.shape; Wt, n, FW, inv = self.Wt, self.n, self.FW, self.inv
        mu = (Ft * Wt).sum((1, 2), keepdim=True) / n; D = Ft - mu; Tz = D * Wt / torch.sqrt((Wt * D * D).sum())
        numF = s1 = S2 = None
        red = (lambda q: q[0]) if C.SEARCH_CH == 1 else (lambda q: q.sum(0))         # a sum over one channel is that channel (exact)
        acc = lambda a, q: q if a is None else a.add_(q)                             # in place: the same additions, no new buffers
        for c in range(0, Fm.shape[0], C.SEARCH_CH):
            S = torch.from_numpy(np.ascontiguousarray(Fm[c:c + C.SEARCH_CH, self.wy:self.wy + H, self.wx:self.wx + W])).to(self.dev).float()   # stored dtype (float16) to the GPU, float32 there (exact)
            FS = torch.fft.rfft2(S); S2 = acc(S2, red(S.mul_(S))); del S
            q = inv(FS * FW); s1 = acc(s1, red(q.mul_(q))); del q
            numF = acc(numF, red(FS.mul_(torch.conj(torch.fft.rfft2(Tz[c:c + C.SEARCH_CH], s=self.shape))))); del FS
        var = inv(torch.fft.rfft2(S2) * FW) - s1 / n; del S2, s1                  # sum over channels of W * S_c^2 = W * (sum S_c^2): one spectrum
        return torch.where(self.ok, inv(numF) / var.clamp(min=1e-6).sqrt(), torch.tensor(-np.inf, device=self.dev))


def fused_ncc(valid, wy, wx, shape, m, tol, dev, pairs, tile=0, stop=None):
    """Sum of w * NCC(Fm, Ft) over pairs [(w, Fm, Ft)] for every placement in the window (rows, cols) at (wy, wx).
    tile > 0: the placements are computed in tiles whose window side is at most about `tile` px (template size added), each tile
    with its own validity and the same NCC, and written into one map: the same scores up to FFT rounding.  The placements are split
    into k equal runs per axis (k = the fewest tiles of that size), so no tile mostly repeats another's placements.  On a Jetson the
    search's FFT planes are what pushes the shared memory into swap (whole 2 m window: about 6000 x 6000 px, GPU peak 2.4 GB).
    stop(): checked before every tile and model; once true -> None (the frame is out of time)."""
    H, W = shape; h, w = m.shape; Ho, Wo = H - h + 1, W - w + 1
    late = lambda: stop is not None and stop()

    def piece(y, x, sh, shared):
        Wn = Window(valid, wy + y, wx + x, sh, m, tol, dev, shared); s = None
        for wt, Fm, Ft in pairs:
            if late(): return None
            q = wt * Wn.ncc(Fm, Ft); s = q if s is None else s + q
        return s
    if not tile or (H <= tile and W <= tile):
        if late(): return None
        return piece(0, 0, shape, None)

    def runs(N, n, t):                                                 # N placements, n template px, tile side t -> (step, tile side)
        s0 = min(N, smooth_even(max(t, n + 512)) - n + 1); k = -(-N // s0); st = -(-N // k)
        return st, smooth_even(st + n - 1)
    sy, ny = runs(Ho, h, tile); sx, nx = runs(Wo, w, tile); ny, nx = min(H, ny), min(W, nx); ey, ex = ny - h + 1, nx - w + 1
    shared = Shared((ny, nx), m, dev); out = torch.empty((Ho, Wo), device=dev)
    for y in range(0, Ho, sy):
        y0 = min(y, Ho - ey); y1 = min(y + sy, Ho)                    # tile start (kept inside the window); rows y..y1 written
        for x in range(0, Wo, sx):
            x0 = min(x, Wo - ex); x1 = min(x + sx, Wo)
            if late(): return None
            p = piece(y0, x0, (ny, nx), shared)
            if p is None: return None
            out[y:y1, x:x1] = p[y - y0:y1 - y0, x - x0:x1 - x0]; del p
    return out


def finite_std(s, rows=512):
    """Sample std (n - 1) of the finite values of s, as s[isfinite(s)].std(), without the boolean index: on the GPU that index
    first builds every finite position as int64 (2 m window, about 6000 x 6000: about 0.5 GB at once), which is where the Jetson's
    GPU allocations failed (Dahisar, 6 NVML asserts at this line).  Two passes over row blocks, sums in float64: equal to the
    float32 torch.std up to rounding (about 1e-7 relative)."""
    n, tot = 0, 0.0
    for i in range(0, s.shape[0], rows):
        b = s[i:i + rows]; f = torch.isfinite(b); n += int(f.sum()); tot += float(torch.where(f, b, 0.0).double().sum())
    if n < 2: return float("nan")
    mu, sq = tot / n, 0.0
    for i in range(0, s.shape[0], rows):
        b = s[i:i + rows]; d = torch.where(torch.isfinite(b), b.double() - mu, 0.0); sq += float((d * d).sum())
    return (sq / (n - 1)) ** 0.5


def peaks(s, r1, r2, n=C.TOP_K):
    """Top-n of a score map with suppression radius r1 after the first peak and r2 after the others (in place).  -> peaks, gap, std."""
    std = finite_std(s) if C.STD_BLOCKS else s[torch.isfinite(s)].std().item(); out = []; gap = None
    for k in range(n):
        j = int(torch.argmax(s)); iy, ix = divmod(j, s.shape[1]); v = s[iy, ix].item()
        if not np.isfinite(v): break
        out.append((iy, ix, v)); rad = r1 if k == 0 else r2
        s[max(0, iy - rad):iy + rad + 1, max(0, ix - rad):ix + rad + 1] = -np.inf
        if k == 0: gap = (v - s.max().item()) / std; s[max(0, iy - r2):iy + r2 + 1, max(0, ix - r2):ix + r2 + 1] = -np.inf
    return out, gap, std
