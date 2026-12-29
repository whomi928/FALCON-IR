"""Lucas-Kanade alignment on model A's structure-channel feature maps (2 or 4 m grid; research lk_d1.align with dof 4): Gauss-Newton similarity warp of a template onto map
features, coarse to fine (blur 3, 1.5, 0 px at 2 m, 15 iterations each).  Used by pan_run.py to verify every top-10
candidate; pan_score.py answers an unanswered frame if the refined NCC beats the best location > 50 m away by 0.05."""
import numpy as np
import torch
import torch.nn.functional as Fn

dev = "cuda" if torch.cuda.is_available() else "cpu"; PAD = 24; BLUR = (3.0, 1.5, 0.0); ITERS = 15


def blur(x, s):
    if s <= 0: return x
    r = int(3 * s); k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s)); k = k / k.sum(); C = x.shape[0]
    x = Fn.conv2d(x[None], k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), padding=(0, r), groups=C)
    return Fn.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), padding=(r, 0), groups=C)[0]


def norm(x, m):
    """Per-channel mean removal inside the mask, one norm over all channels (the search's NCC)."""
    n = m.sum(); x = (x - (x * m).sum((1, 2), keepdim=True) / n) * m
    return x / x.pow(2).sum().sqrt().clamp(min=1e-9)


def align(Fs, V, T, M, tl):
    """Template features T (C,h,w), mask M (h,w), map features Fs (C,H,W) with validity V, start top-left tl (row, col,
    2 m px).  -> (p, ncc0, ncc1); p = (ty, tx, a, b): map = tl + c + t + [[1+a, -b], [b, 1+a]] (u - c), (x, y) order."""
    C, h, w = T.shape; H, W = V.shape; r0, c0 = int(np.floor(tl[0])) - PAD, int(np.floor(tl[1])) - PAD
    a0, b0, a1, b1 = max(r0, 0), max(c0, 0), min(r0 + h + 2 * PAD, H), min(c0 + w + 2 * PAD, W)
    if a1 - a0 < h // 2 or b1 - b0 < w // 2: return None
    win = torch.zeros(C, h + 2 * PAD, w + 2 * PAD, device=dev); vw = torch.zeros(1, h + 2 * PAD, w + 2 * PAD, device=dev)
    win[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = Fs[:, a0:a1, b0:b1]; vw[0, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = V[a0:a1, b0:b1]
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    cy, cx = (h - 1) / 2, (w - 1) / 2; dr, dc = yy - cy, xx - cx
    oy, ox = tl[0] - r0 + cy, tl[1] - c0 + cx                                             # template centre in window px
    p = torch.zeros(4, device=dev); Hw, Ww = win.shape[1:]
    def sample(img, py, px):
        g = torch.stack([px / (Ww - 1) * 2 - 1, py / (Hw - 1) * 2 - 1], -1)[None]
        return Fn.grid_sample(img[None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    def coords(p):
        ty, tx, a, b = p; return oy + ty + b * dc + (1 + a) * dr, ox + tx + (1 + a) * dc - b * dr
    def ncc(Tn, Sw, m):
        return float((Tn * norm(Sw, m)).sum())
    for s in BLUR:
        Tb, Wb = blur(T, s), blur(win, s); gy, gx = torch.gradient(Wb, dim=(1, 2))
        for it in range(ITERS):
            py, px = coords(p); Sw = sample(Wb, py, px); m = M * (sample(vw, py, px)[0] > 0.99)
            n = m.sum(); Tn = norm(Tb, m)
            mu = (Sw * m).sum((1, 2), keepdim=True) / n; Sc = (Sw - mu) * m; sd = Sc.pow(2).sum().sqrt().clamp(min=1e-9)
            res = (Sc / sd - Tn).flatten()
            Gy, Gx = sample(gy, py, px) * m / sd, sample(gx, py, px) * m / sd
            J = torch.stack([Gy, Gx, Gx * dc + Gy * dr, -Gx * dr + Gy * dc], -1).reshape(-1, 4)
            A = J.T @ J; g = J.T @ res; A = A + 1e-3 * torch.diag(torch.diag(A)).clamp(min=1e-9) * torch.eye(len(g), device=dev)
            d = -torch.linalg.solve(A.cpu(), g.cpu()).to(dev); p = p + d     # 4 x 4 on the CPU: the Jetson torch wheel's GPU solver needs a newer cuSOLVER than JetPack 6 has
            if float(d[:2].abs().max()) < 0.01: break
    py0, px0 = coords(torch.zeros(4, device=dev)); m0 = M * (sample(vw, py0, px0)[0] > 0.99); T0 = norm(T, m0)
    n0 = ncc(T0, sample(win, py0, px0), m0)
    py1, px1 = coords(p); m1 = M * (sample(vw, py1, px1)[0] > 0.99); n1 = ncc(norm(T, m1), sample(win, py1, px1), m1)
    return p.cpu().numpy(), n0, n1


def drone(tl, p, a2, h, w, g=2):
    """Drone position (map metres) for template top-left tl (g-m px), warp p, drone offset a2 (metres)."""
    ty, tx, a, b = p; cy, cx = (h - 1) / 2, (w - 1) / 2; dr, dc = a2[0] / g - cy, a2[1] / g - cx
    return g * (tl[0] + cy + ty + b * dc + (1 + a) * dr), g * (tl[1] + cx + tx + (1 + a) * dc - b * dr)


# ---------------------------------------------------------------------- batched LK (jashan, eb6d8e7; Jetson-safe solve)
def _norm_b(x, m):
    """norm() for a batch: x (B, C, h, w), m (B, 1, h, w)."""
    n = m.sum((2, 3), keepdim=True).clamp(min=1.0); c = (x - (x * m).sum((2, 3), keepdim=True) / n) * m
    return c / c.pow(2).sum((1, 2, 3), keepdim=True).sqrt().clamp(min=1e-9)


import os
NO_J = os.environ.get("FALCON_LK_NO_J", "1") == "1"


def _basis(dr, dc):
    """Per-pixel factors of the similarity Jacobian (dr, dc: (h, w)) -> dict of flattened maps."""
    f = lambda x: x.reshape(-1)
    return dict(dr=f(dr), dc=f(dc), drr=f(dr * dr), dcc=f(dc * dc), drc=f(dr * dc), d2=f(dc * dc - dr * dr))


def _normal_eq(Gy, Gx, res, Q):
    """J^T J and J^T res without building J (B, C*N, 4): the columns are Gy, Gx, Gx dc + Gy dr, -Gx dr + Gy dc, so every entry is a
    pixel sum of the channel-summed maps a = sum Gy^2, b = sum Gx^2, e = sum Gx Gy (and p = sum Gy res, q = sum Gx res) times a
    factor in (dr, dc).  The same 4 x 4 and 4-vector up to float32 summation order; about a third of the memory traffic."""
    B = Gy.shape[0]; fl = lambda x: x.reshape(B, -1)
    a, b, e = fl((Gy * Gy).sum(1)), fl((Gx * Gx).sum(1)), fl((Gx * Gy).sum(1)); pp, qq = fl((Gy * res).sum(1)), fl((Gx * res).sum(1))
    S = lambda x, k=None: (x if k is None else x * Q[k]).sum(1)
    A = Gy.new_empty(B, 4, 4)
    ent = {(0, 0): S(a), (1, 1): S(b), (0, 1): S(e),
           (0, 2): S(e, "dc") + S(a, "dr"), (0, 3): S(a, "dc") - S(e, "dr"),
           (1, 2): S(b, "dc") + S(e, "dr"), (1, 3): S(e, "dc") - S(b, "dr"),
           (2, 2): S(b, "dcc") + 2 * S(e, "drc") + S(a, "drr"), (3, 3): S(b, "drr") - 2 * S(e, "drc") + S(a, "dcc"),
           (2, 3): S(a - b, "drc") + S(e, "d2")}
    for (i, j), v in ent.items(): A[:, i, j] = A[:, j, i] = v
    g = torch.stack([S(pp), S(qq), S(qq, "dc") + S(pp, "dr"), S(pp, "dc") - S(qq, "dr")], 1)
    return A, g


def _gram(J):
    """J^T J of J (B, N, 4) from the 10 distinct column products.  Same 4 x 4 as J.transpose(1, 2) @ J up to float32 summation
    order; that product is a (4 x N) @ (N x 4) GEMM for which cuBLAS picks a slow kernel (425 ms per call on a 4 m, 985 x 984
    template, 90 % of LK's time)."""
    c = J.unbind(-1); A = J.new_empty(J.shape[0], 4, 4)
    for i in range(4):
        for j in range(i, 4): A[:, i, j] = A[:, j, i] = (c[i] * c[j]).sum(1)
    return A


def align_batch(Fm, V, T, M, tls, cap=2.4e7, stop=None):
    """align() for every start in tls at once (same steps, same per-candidate stopping), reading the map features Fm (C, H, W) and
    validity V (H, W) directly (numpy memmaps).  The 4 x 4 solves of all candidates go to the CPU in one call per iteration (the
    Jetson torch wheel's GPU solver needs a newer cuSOLVER than JetPack 6).  Candidates are split into groups of at most `cap`
    window values to bound GPU memory.  stop(): checked every iteration; once true, every candidate gets None (the frame is out of
    time; LK then gives no answer).  -> list of (p, ncc0, ncc1) or None."""
    C, h, w = T.shape; Hw, Ww = h + 2 * PAD, w + 2 * PAD; G_ = max(1, int(cap // (C * Hw * Ww)))
    if len(tls) > G_:
        out = []
        for i in range(0, len(tls), G_):
            q = align_batch(Fm, V, T, M, tls[i:i + G_], cap, stop)
            if stop is not None and stop(): return [None] * len(tls)
            out += q
        return out
    B = len(tls); H, W = V.shape; win = torch.zeros(B, C, Hw, Ww, device=dev); vw = torch.zeros(B, 1, Hw, Ww, device=dev); ok = torch.zeros(B, dtype=torch.bool, device=dev)
    cy, cx = (h - 1) / 2, (w - 1) / 2; oy = np.zeros(B, np.float32); ox = np.zeros(B, np.float32)
    for b, tl in enumerate(tls):
        r0, c0 = int(np.floor(tl[0])) - PAD, int(np.floor(tl[1])) - PAD; a0, b0, a1, b1 = max(r0, 0), max(c0, 0), min(r0 + Hw, H), min(c0 + Ww, W)
        if a1 - a0 < h // 2 or b1 - b0 < w // 2: continue
        win[b, :, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = torch.from_numpy(np.ascontiguousarray(Fm[:, a0:a1, b0:b1])).to(dev)     # stored dtype to the GPU; the copy into float32 is exact
        vw[b, 0, a0 - r0:a1 - r0, b0 - c0:b1 - c0] = torch.from_numpy(np.ascontiguousarray(V[a0:a1, b0:b1])).to(dev)
        oy[b], ox[b] = tl[0] - r0 + cy, tl[1] - c0 + cx; ok[b] = True
    if not ok.any(): return [None] * B
    yy, xx = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32), torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    dr, dc = (yy - cy)[None], (xx - cx)[None]; OY, OX = torch.from_numpy(oy).to(dev).view(B, 1, 1), torch.from_numpy(ox).to(dev).view(B, 1, 1)
    Mt = M[None, None].float(); p = torch.zeros(B, 4, device=dev)
    if NO_J: Q = _basis(dr[0], dc[0])
    def coords(q):
        ty, tx, a, b = (q[:, i, None, None] for i in range(4)); return OY + ty + b * dc + (1 + a) * dr, OX + tx + (1 + a) * dc - b * dr
    def sample(img, py, px):
        return Fn.grid_sample(img, torch.stack([px / (Ww - 1) * 2 - 1, py / (Hw - 1) * 2 - 1], -1), mode="bilinear", padding_mode="zeros", align_corners=True)
    for s in BLUR:
        Tb, Wb = blur(T, s), torch.stack([blur(x, s) for x in win]); gy, gx = torch.gradient(Wb, dim=(2, 3)); act = ok.clone()
        for it in range(ITERS):
            if stop is not None and stop(): return [None] * B
            py, px = coords(p); Sw = sample(Wb, py, px); m = Mt * (sample(vw, py, px) > 0.99)
            Tn = _norm_b(Tb[None].expand(B, -1, -1, -1), m); n = m.sum((2, 3), keepdim=True)
            mu = (Sw * m).sum((2, 3), keepdim=True) / n; Sc = (Sw - mu) * m; sd = Sc.pow(2).sum((1, 2, 3), keepdim=True).sqrt().clamp(min=1e-9)
            res = (Sc / sd - Tn).reshape(B, -1); Gy, Gx = sample(gy, py, px) * m / sd, sample(gx, py, px) * m / sd
            if NO_J: A, g = _normal_eq(Gy, Gx, res.view_as(Gy), Q)
            else:
                J = torch.stack([Gy, Gx, Gx * dc[:, None] + Gy * dr[:, None], -Gx * dr[:, None] + Gy * dc[:, None]], -1).reshape(B, -1, 4)
                A = _gram(J); g = (J.transpose(1, 2) @ res[..., None])[..., 0]
            A = A + 1e-3 * torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2)).clamp(min=1e-9) * torch.eye(4, device=dev)
            Ac, gc, ac = A.cpu(), g.cpu(), act.cpu(); d = torch.zeros(B, 4)
            if ac.any(): d[ac] = -torch.linalg.solve(Ac[ac], gc[ac])
            p = p + d.to(dev); conv = d[:, :2].abs().amax(1) < 0.01; act = act & ~conv.to(dev)
            if not act.any(): break
    def ncc_at(q):
        py, px = coords(q); m = Mt * (sample(vw, py, px) > 0.99); return (_norm_b(T[None].expand(B, -1, -1, -1), m) * _norm_b(sample(win, py, px), m)).sum((1, 2, 3))
    n0, n1 = ncc_at(torch.zeros_like(p)).cpu().numpy(), ncc_at(p).cpu().numpy(); pc = p.cpu().numpy(); okc = ok.cpu().numpy()
    return [(pc[b], float(n0[b]), float(n1[b])) if okc[b] and np.isfinite(n0[b]) and np.isfinite(n1[b]) else None for b in range(B)]
