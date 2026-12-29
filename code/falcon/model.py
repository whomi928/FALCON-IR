"""Search CNNs and their input (research sf_model.py + pokhran gpu_struct.py, inference only).
Input = structure channels: MIND (8 offsets of 2 px) + log-Gabor amplitude (6 orientations), each with its local mean removed
(normalised Gaussian, sigma s) and zeroed outside `valid`.  Model A and the scale-fine-tuned pair take struct(s) (14 channels);
the two-scale shared-trunk CNN takes struct(s/4) + struct(s) (28 channels).  struct() is the numpy reference; struct_gpu() is the
same operations in torch (equal to 2e-6, research gpu_struct28_check.py) and computes MIND / log-Gabor once for both inputs."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------- input channels, numpy (map preprocessing fallback, reference)
_LGB = {}


def _lg_bank(h, w, lams=(3, 6, 12, 24), n=6):
    if (h, w) not in _LGB:
        if len(_LGB) > 16: _LGB.clear()
        fy = np.fft.fftfreq(h)[:, None]; fx = np.fft.fftfreq(w)[None, :]; r = np.hypot(fy, fx); r[0, 0] = 1; th = np.arctan2(fy, fx); B = []
        for k in range(n):
            d = np.angle(np.exp(1j * (th - k * np.pi / n))); ang = np.exp(-d ** 2 / (2 * (0.55 * np.pi / n) ** 2))
            B.append(sum(np.exp(-np.log(r * l) ** 2 / (2 * np.log(.55) ** 2)) * ang * (r != 1) for l in lams))
        _LGB[(h, w)] = np.stack(B).astype(np.complex64)
    return _LGB[(h, w)]


def struct(x, valid=None, s=24, pad=32, d=2):
    x = x.astype(np.float32); H, W = x.shape; v = np.ones((H, W), np.float32) if valid is None else valid.astype(np.float32)
    a = np.pad(x, pad, mode="reflect"); D = []
    for dy, dx in ((0, d), (d, 0), (d, d), (d, -d), (0, -d), (-d, 0), (-d, -d), (-d, d)):
        D.append(gaussian_filter((a - np.roll(a, (dy, dx), (0, 1))) ** 2, d / 2, mode="reflect"))
    D = np.stack(D); vv = D.mean(0, keepdims=True) + 1e-6; vv = np.maximum(vv, 1e-3 * vv.mean()); Mi = np.exp(-D / vv); Mi = Mi / (Mi.max(0, keepdims=True) + 1e-6)
    Fa = np.fft.fft2(a - a.mean()); am = np.abs(np.fft.ifft2(Fa[None] * _lg_bank(*a.shape)))
    am = am / (np.sqrt((am * am).sum(0, keepdims=True)) + 1e-6)
    out = np.concatenate([Mi, am])[:, pad:pad + H, pad:pad + W].astype(np.float32)
    g = lambda q: gaussian_filter(q, s, mode="reflect"); w = np.maximum(g(v), 1e-3)
    return np.stack([(c - g(c * v) / w) * v for c in out]).astype(np.float32)


def inputs_numpy(x, valid, s, cins):
    r, st = {}, {}
    get = lambda q: st.setdefault(q, struct(x, valid, s=q))
    for c in cins: r[c] = torch.from_numpy(get(s) if c == 14 else np.concatenate([get(s / 4), get(s)]))
    return r


# ---------------------------------------------------------------- input channels, torch (GPU)
def _sym_idx(n, r, device):
    i = torch.arange(-r, n + r, device=device); j = torch.remainder(i, 2 * n)
    return torch.where(j >= n, 2 * n - 1 - j, j)                                   # scipy 'reflect' (half-sample symmetric)


def _gauss(a, sigma):
    """scipy.ndimage.gaussian_filter(a, sigma, mode='reflect') over the last two axes (truncate 4.0, separable)."""
    r = int(4.0 * sigma + 0.5); x = torch.arange(-r, r + 1, device=a.device, dtype=torch.float64)
    k = torch.exp(-0.5 * (x / sigma) ** 2); k = (k / k.sum()).to(a.dtype)
    sh = a.shape; a = a.reshape(-1, 1, sh[-2], sh[-1])
    a = a.index_select(3, _sym_idx(sh[-1], r, a.device)); a = F.conv2d(a, k.view(1, 1, 1, -1))
    a = a.index_select(2, _sym_idx(sh[-2], r, a.device)); a = F.conv2d(a, k.view(1, 1, -1, 1))
    return a.reshape(sh)


_LGT = {}
LG_F32 = __import__("os").environ.get("FALCON_LG_F32", "1") == "1"   # log-Gabor bank computed in float32 (values within ~1 float32 ulp of the float64 build)


def _lg_bank_t(h, w, dev, lams=(3, 6, 12, 24), n=6):
    if (h, w, str(dev)) not in _LGT:
        _LGT.clear()
        dt = torch.float32 if LG_F32 else torch.float64                         # the bank is rounded to float32 below anyway; float32 maths is far cheaper on a Jetson GPU
        fy = torch.fft.fftfreq(h, dtype=dt, device=dev)[:, None]; fx = torch.fft.fftfreq(w, dtype=dt, device=dev)[None, :]
        r = torch.hypot(fy, fx); r[0, 0] = 1; th = torch.atan2(fy, fx); B = []
        for k in range(n):
            d = torch.angle(torch.exp(1j * (th - k * math.pi / n))); ang = torch.exp(-d ** 2 / (2 * (0.55 * math.pi / n) ** 2))
            B.append(sum(torch.exp(-torch.log(r * l) ** 2 / (2 * math.log(.55) ** 2)) * ang * (r != 1) for l in lams).to(torch.float32).to(torch.float64))
        _LGT[(h, w, str(dev))] = B                                                  # complex64 rounding of a real bank = float32 rounding
    return _LGT[(h, w, str(dev))]


@torch.no_grad()
def inputs_gpu(x, valid, s, cins, dev, pad=32, d=2):
    """{cin: (cin, H, W) float32 on dev} for cin in cins (14 and / or 28), one MIND + log-Gabor pass."""
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev); H, W = xt.shape
    v = torch.ones_like(xt) if valid is None else torch.from_numpy(np.ascontiguousarray(valid)).to(dev).float()
    a = F.pad(xt[None, None], (pad, pad, pad, pad), mode="reflect")[0, 0]
    D = torch.stack([_gauss((a - torch.roll(a, (dy, dx), (0, 1))) ** 2, d / 2)
                     for dy, dx in ((0, d), (d, 0), (d, d), (d, -d), (0, -d), (-d, 0), (-d, -d), (-d, d))])
    vv = D.mean(0, keepdim=True) + 1e-6; vv = torch.maximum(vv, 1e-3 * vv.mean()); Mi = torch.exp(-D / vv); Mi = Mi / (Mi.max(0, keepdim=True).values + 1e-6)
    del D
    a64 = a.double(); Fa = torch.fft.fft2(a64 - a64.mean()); am = []
    for b in _lg_bank_t(*a.shape, dev): am.append(torch.fft.ifft2(Fa * b).abs())
    am = torch.stack(am); am = am / (torch.sqrt((am * am).sum(0, keepdim=True)) + 1e-6); del Fa
    out = torch.cat([Mi, am.float()])[:, pad:pad + H, pad:pad + W]; del Mi, am
    ds = {}

    def demean(q):
        if q not in ds:
            w = torch.clamp(_gauss(v, q), min=1e-3); ds[q] = torch.stack([(c - _gauss(c * v, q) / w) * v for c in out])
        return ds[q]
    return {c: demean(s) if c == 14 else torch.cat([demean(s / 4), demean(s)]) for c in cins}


def inputs(x, valid, s, cins, dev):
    """Structure-channel inputs; on the GPU when there is one and it has room, else numpy (same values to 2e-6)."""
    if dev == "cuda":
        try: return inputs_gpu(x, valid, s, cins, dev)
        except torch.OutOfMemoryError: torch.cuda.empty_cache()
    return {c: t.to(dev) for c, t in inputs_numpy(x, valid, s, cins).items()}


# ---------------------------------------------------------------- networks
class Branch(nn.Module):
    """Dilated branch (model A and the scale-fine-tuned pair): 3x3 convs at dilation 1-2-4-8-2-1, GroupNorm, GELU, 1x1 head."""
    def __init__(self, c=32, out=4, dil=(1, 2, 4, 8, 2, 1), cin=14):
        super().__init__(); layers = []
        for d in dil: layers += [nn.Conv2d(cin, c, 3, padding=d, dilation=d, padding_mode="reflect"), nn.GroupNorm(4, c), nn.GELU()]; cin = c
        layers.append(nn.Conv2d(c, out, 1)); self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)


class MARMBlock(nn.Module):
    """Two-scale shared-trunk block: depthwise 3x3 at dilation 1 / 2 / 4 and a 1x5 + 5x1 strip, 1x1 fuse, GroupNorm, modality affine."""
    def __init__(self, c):
        super().__init__()
        dw = lambda k, d=1: nn.Conv2d(c, c, k, padding=d * (k - 1) // 2, dilation=d, groups=c, padding_mode="reflect")
        self.d1, self.d2, self.d4 = dw(3, 1), dw(3, 2), dw(3, 4)
        self.sh = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, padding_mode="reflect"); self.sv = nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c, padding_mode="reflect")
        self.fuse = nn.Conv2d(4 * c, c, 1); self.gn = nn.GroupNorm(4, c, affine=False)
        self.gamma = nn.Parameter(torch.ones(2, c)); self.beta = nn.Parameter(torch.zeros(2, c))
    def forward(self, x, m):
        y = self.fuse(torch.cat([self.d1(x), self.d2(x), self.d4(x), self.sv(self.sh(x))], 1))
        return x + F.gelu(self.gn(y) * self.gamma[m].view(1, -1, 1, 1) + self.beta[m].view(1, -1, 1, 1))


class MARMShared(nn.Module):
    def __init__(self, c=32, out=8, n=4):
        super().__init__(); self.blocks = nn.ModuleList([MARMBlock(c) for _ in range(n)]); self.head = nn.Conv2d(c, out, 1)
    def forward(self, x, m):
        for b in self.blocks: x = b(x, m)
        return self.head(x)


class MARMBranch(nn.Module):
    def __init__(self, cin, c, shared, m):
        super().__init__(); self.m = m
        self.stem = nn.Sequential(nn.Conv2d(cin, c, 1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1, padding_mode="reflect"), nn.GroupNorm(4, c), nn.GELU())
        object.__setattr__(self, "_shared", shared)                               # owned by SharedFeature.shared
    def forward(self, x): return self._shared(self.stem(x), self.m)


class SharedFeature(nn.Module):
    def __init__(self, kind, cin, c_out):
        super().__init__(); self.kind, self.cin, self.c_out = kind, cin, c_out
        if kind == "marm":
            self.shared = MARMShared(32, c_out); self.thermal, self.sat = MARMBranch(cin, 32, self.shared, 0), MARMBranch(cin, 32, self.shared, 1)
        else: self.thermal, self.sat = Branch(out=c_out, cin=cin), Branch(out=c_out, cin=cin)
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.05)))

    @classmethod
    def load(cls, path, dev):
        sd = torch.load(path, map_location="cpu")
        if "shared.head.weight" in sd: m = cls("marm", sd["thermal.stem.0.weight"].shape[1], sd["shared.head.weight"].shape[0])
        else:
            last = max((k for k in sd if k.startswith("sat.net.") and sd[k].ndim == 4), key=lambda k: int(k.split(".")[2]))
            m = cls("dilated", sd["thermal.net.0.weight"].shape[1], sd[last].shape[0])
        m.load_state_dict(sd, strict=True); return m.to(dev).eval()
