"""One frame, on its own (kyla's search + croc's matching + Ashutosh's Photo-View; branch ashuxcrocxkyla):
  1. ortho templates at 2 m and 1 m, anchored at the prior;
  2. grid 2 / 4 / 8 m by template size; fused search of two CNNs (A + marm; 8 m: the scale-fine-tuned pair) in the dynamic window; top-10;
  3. below 150 m: satellite-crop rerank of the 10 candidates (model A on the map crop alone);
  4. 1 m matching (croc, Siddh's settings): below 150 m fine-tuned LoFTR (gap + inliers rule), then XoFTR; from 150 m XoFTR
     (ft_best below 250 m, ft_ms_best above; fp16), then MINIMA-LoFTR; croc's inlier accept rules; crop margin and shift cap 64 m
     (128 m on the 8 m grid); pose refit of a matched answer;
  5. unanswered: LK on model A's features (2 / 4 m grid; off on 8 m), then the MIND verifier on the frame's grid;
  6. Photo-View (no answer, or tilt >= 10 deg): the 1 m map rendered into the raw camera view, XoFTR + PnP on the top 5 candidates.
Nothing is kept between frames except what comes from the map and the models."""
import json, math, os, sys, threading, time
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from . import config as C, geom as G, lk as L, matcher as M, mind as MD, pose as PP, search as SE, cmatch as CM, photoview as PV
from .model import SharedFeature, inputs

dev = "cuda" if torch.cuda.is_available() else "cpu"
AC = lambda: torch.autocast(dev, dtype=torch.float16 if C.NET_FP16 else torch.bfloat16)
JETSON = dev == "cuda" and torch.cuda.get_device_properties(0).is_integrated   # CPU and GPU share one memory


def free_gpu(trim_maps=True):
    """Return cached GPU blocks after the search (the largest peak) and at the end of each frame: CPU and GPU share one memory on a
    Jetson, so nothing is held between frames (no start-up reserve in this package).  The matcher, LK and MIND reuse the cache.
    Also drops cuFFT's plan cache (jashan4, 3999893): one plan with its own work area per FFT size seen, and the search's tile
    sizes change from frame to frame, so the cached plans pile up in the memory CPU and GPU share."""
    if dev == "cuda":
        import gc; gc.collect(); torch.cuda.synchronize(); torch.backends.cuda.cufft_plan_cache.clear(); torch.cuda.empty_cache()
    reclaim(trim_maps=trim_maps)


_MAPS = []                                                                    # the map memmaps (Pipeline.__init__), for reclaim()
_MAP_TIERS = {"t1": [], "t2a": [], "t2b": []}


def _meminfo_mb(key):
    try:
        with open("/proc/meminfo") as fp:
            for line in fp:
                if line.startswith(key + ":"): return float(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError): pass
    return 0.0


def _mem_stats():
    """Return (mem_free_mb, file_cache_mb, mem_avail_mb) from /proc/meminfo."""
    vals = {}
    try:
        with open("/proc/meminfo") as fp:
            for line in fp:
                k, _, rest = line.partition(":")
                if k in ("MemFree", "Cached", "Shmem", "MemAvailable"):
                    vals[k] = float(rest.split()[0]) / 1024.0
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0, 0.0
    if not vals:
        return 0.0, 0.0, 0.0
    free_mb = vals.get("MemFree", 0.0)
    file_mb = max(0.0, vals.get("Cached", 0.0) - vals.get("Shmem", 0.0))
    avail_mb = vals.get("MemAvailable", 0.0)
    return free_mb, file_mb, avail_mb


def _rss_mb():
    try:
        with open("/proc/self/statm") as fp: return int(fp.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
    except (OSError, ValueError, IndexError): return 0.0


def _trim_heap():
    import ctypes, gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _rss_limit_mb(ram_gb):
    """Scale process RSS trim threshold with total RAM (48%, fallback 3600 MiB)."""
    return round(ram_gb * 1024.0 * 0.48, 1) if (math.isfinite(ram_gb) and ram_gb > 0.0) else 3600.0


def _avail_floor_mb(ram_gb):
    """Scale MemAvailable reclaim floor with total RAM (30%, fallback 2600 MiB)."""
    return round(ram_gb * 1024.0 * 0.30, 1) if (math.isfinite(ram_gb) and ram_gb > 0.0) else 2600.0


def ensure_mem_headroom(min_free_mb, trim_maps=True, emerg_free_mb=None, force_t2a=False):
    """Evict t1 -> t2a (only below FREE_FLOOR_T2A unless force_t2a) -> t2b (only below emerg_mb)."""
    if not sys.platform.startswith("linux") or not trim_maps:
        return []
    t2a_floor = min_free_mb if force_t2a else min(min_free_mb, C.FREE_FLOOR_T2A)
    emerg_mb = min(C.FREE_FLOOR_EMERG if emerg_free_mb is None else emerg_free_mb, t2a_floor)
    mem_free_mb, _, _ = _mem_stats()
    evicted = []
    if mem_free_mb < min_free_mb:
        drop_map_cache(("t1",))
        evicted.append("t1")
        mem_free_mb, _, _ = _mem_stats()
    if mem_free_mb < t2a_floor:
        drop_map_cache(("t2a",))
        evicted.append("t2a")
        mem_free_mb, _, _ = _mem_stats()
    if mem_free_mb < min_free_mb and mem_free_mb < emerg_mb:
        drop_map_cache(("t2b",))
        evicted.append("t2b")
    if evicted or _rss_mb() > _rss_limit_mb(C._RAM_GB):
        _trim_heap()
    return evicted


def reclaim(force=False, trim_maps=True):
    """Ensure free physical memory headroom; in 'tiered' mode gates on MemFree instead of MemAvailable."""
    if not sys.platform.startswith("linux"): return
    rss_limit = _rss_limit_mb(C._RAM_GB)
    if C.CACHE_MODE == "tiered" and not force:
        if trim_maps:
            ensure_mem_headroom(C.FREE_FLOOR_STAGE2, trim_maps=True)
        elif _rss_mb() > rss_limit or _mem_stats()[0] < C.FREE_FLOOR_STAGE2:
            _trim_heap()
        return
    avail = _meminfo_mb("MemAvailable")
    if not (force or 0.0 < avail < _avail_floor_mb(C._RAM_GB) or _rss_mb() > rss_limit): return
    if trim_maps:
        drop_map_cache(("t1", "t2a", "t2b"))
    _trim_heap()
    if dev == "cuda":
        torch.backends.cuda.cufft_plan_cache.clear(); torch.cuda.empty_cache()


def gpu_peak():
    return f" {torch.cuda.max_memory_reserved() / 2 ** 30:.2f}GB" if dev == "cuda" else ""


def ld(name): return np.load(f"{C.PRE}/{name}.npy", mmap_mode="r") if os.path.exists(f"{C.PRE}/{name}.npy") else None


class GrayValid:
    """valid1 read as gray1 > 0 (preprocess writes no-data as 0 and valid1 = gray1 > 0; tools/check_valid1.py verifies this on the
    whole map and records it in meta.json).  Saves reading valid1 (0.4 GiB of page cache on Pokhran)."""
    def __init__(self, g): self.g, self.shape, self.dtype = g, g.shape, np.dtype(bool)
    def __getitem__(self, k): return np.asarray(self.g[k]) > 0


_FD = {}


def _fd(a):
    return _FD.get(a.filename) or _FD.setdefault(a.filename, os.open(a.filename, os.O_RDONLY))


def prefetch(a, rows, cols=None, stop_evt=None):
    """posix_fadvise(WILLNEED) on rows [r0, r1) in <=32 MB chunks or per-row on narrow wide-map slices; honors stop_evt."""
    if (stop_evt is not None and stop_evt.is_set()) or not C.PREFETCH or a is None or not getattr(a, "filename", None) or not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = _fd(a); it = a.itemsize; row = a.shape[-1] * it
        r0, r1 = max(0, int(rows[0])), min(a.shape[-2], int(rows[1]))
        if r1 <= r0:
            return
        n_ch = a.shape[0] if a.ndim == 3 else 1
        part = C.PREFETCH_COLS and cols is not None and (cols[1] - cols[0]) < 0.75 * a.shape[-1]
        if not part or row <= 4096:
            chunk_rows = max(1, (32 << 20) // max(row, 1))
            for c in range(n_ch):
                if stop_evt is not None and stop_evt.is_set():
                    return
                band = c * a.shape[-2] if a.ndim == 3 else 0
                for y in range(r0, r1, chunk_rows):
                    if stop_evt is not None and stop_evt.is_set():
                        return
                    cnt = min(chunk_rows, r1 - y)
                    os.posix_fadvise(fd, a.offset + (band + y) * row, cnt * row, os.POSIX_FADV_WILLNEED)
            return
        c0, c1 = max(0, int(cols[0])), min(a.shape[-1], int(cols[1]))
        if c1 <= c0:
            return
        n = (c1 - c0) * it
        for c in range(n_ch):
            if stop_evt is not None and stop_evt.is_set():
                return
            band = c * a.shape[-2] if a.ndim == 3 else 0
            base = a.offset + band * row + c0 * it
            for y in range(r0, r1):
                if stop_evt is not None and (y & 15) == 0 and stop_evt.is_set():
                    return
                os.posix_fadvise(fd, base + y * row, n, os.POSIX_FADV_WILLNEED)
    except OSError: pass


def drop_map_cache(tiers=("t1", "t2a", "t2b")):
    """Drop resident pages for the named _MAP_TIERS via madvise(MADV_DONTNEED) + posix_fadvise(DONTNEED)."""
    if not sys.platform.startswith("linux"): return
    import ctypes
    try: libc = ctypes.CDLL("libc.so.6"); libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; page = os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError): return
    targets = [a for t in tiers for a in _MAP_TIERS.get(t, ())]
    if not any(_MAP_TIERS.values()):
        targets = _MAPS
    for a in targets:
        if not isinstance(a, np.memmap) or not a.nbytes or not getattr(a, "filename", None): continue
        try:
            p = int(a.ctypes.data); q = p & ~(page - 1); libc.madvise(ctypes.c_void_p(q), ctypes.c_size_t(int(a.nbytes) + p - q), 4)
            os.posix_fadvise(_fd(a), 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, ValueError): pass


DUMP = os.environ.get("FALCON_DUMP")                                               # local tests only: one JSON line per frame (candidates, stage)


class Pipeline:
    def __init__(self):
        j = json.load(open(f"{C.PRE}/meta.json")); self.grid = G.Grid(j["crs"], j["E0"], j["N0"])
        self.grid_bg = G.Grid(j["crs"], j["E0"], j["N0"])                              # own transformers for the 1 m ortho thread (pyproj objects are not thread-safe)
        self.g1, self.v1, self.g2 = ld("gray1"), ld("valid1"), ld("gray2")
        mods = {k: SharedFeature.load(f"{C.MODELS}/{f}", dev) for k, f in (("A", C.M_A), ("B", C.M_B), ("A8", C.M_A8), ("B8", C.M_B8))}
        if C.VALID1_GRAY and j.get("valid1_is_gray_pos"): self.v1 = GrayValid(self.g1)
        if self.g2 is not None and self.g2.dtype == np.float64:
            print("[falcon] gray2.npy is float64: twice the reads and page cache of the float32 the package writes (same values once cast); re-push it as float32", file=sys.stderr, flush=True)
        self.MA = mods["A"]; v2 = ld("valid2"); self.fine = {1: (self.g1, self.v1), 2: (self.g2, v2)}                          # map at the fine template's ground size
        # per grid: validity, (model, map features) of the two search models; LK reads model A's features on 2 / 4 m
        lev = {2: dict(v=v2, pair=((mods["A"], ld("feat2_A")), (mods["B"], ld("feat2_B")))),
                    4: dict(v=ld("valid4"), pair=((mods["A"], ld("feat4_A")), (mods["B"], ld("feat4_B")))),
                    8: dict(v=ld("valid8"), pair=((mods["A8"], ld("feat8_A8")), (mods["B8"], ld("feat8_B8"))))}
        self.lev = {g: L_ for g, L_ in lev.items() if L_["v"] is not None and all(F_ is not None for _, F_ in L_["pair"])}
        assert 2 in self.lev, "preprocess/ lacks the 2 m map features"
        def _dedup(seq):
            seen, out = set(), []
            for x in seq:
                if isinstance(x, np.memmap) and id(x) not in seen:
                    seen.add(id(x)); out.append(x)
            return out
        _MAP_TIERS["t1"] = _dedup((self.g1, self.v1))
        _MAP_TIERS["t2a"] = _dedup(F_ for _, F_ in self.lev[2]["pair"])
        _MAP_TIERS["t2b"] = _dedup(
            [self.g2] + [L_["v"] for L_ in self.lev.values()]
            + [F_ for g_ in (4, 8) if g_ in self.lev for _, F_ in self.lev[g_]["pair"]]
        )
        _MAPS[:] = [*_MAP_TIERS["t1"], *_MAP_TIERS["t2a"], *_MAP_TIERS["t2b"]]
        self.cm = CM.load(); self.rule = json.load(open(f"{C.MODELS}/{C.FT_RULE}"))         # croc's matchers (LoFTR ones with TensorRT) and rule

    # ------------------------------------------------------------------ templates and search
    def templates(self, r, th, prior):
        Ep, Np = self.grid.to_utm.transform(prior[1], prior[0]); o2, m2, (r2, c2), uv2 = G.ortho(r, th, self.grid, 2.0, prior, return_uv=True)
        a = lambda rr, cc, g: ((self.grid.N0 - rr * g) - Np, Ep - (self.grid.E0 + cc * g))
        o2 = o2.astype(np.float16).astype(np.float32)
        if C.O1_CAP > 0 and 4 * m2.size > C.O1_CAP and all(x is not None for x in self.fine.get(2, (None, None))):   # coarse fine template: the 2 m ortho, against the 2 m map
            return dict(o2=o2, m2=m2, a2=a(r2, c2, 2.0), o1=o2, m1=m2, a1=a(r2, c2, 2.0), uv=uv2, s1=2)
        f = dict(o2=o2, m2=m2, a2=a(r2, c2, 2.0), uv=uv2, s1=1)

        def one_m():
            res = G.ortho(r, th, self.grid_bg, 1.0, prior, return_uv=True, stop=stop_evt.is_set)
            if res is None: return None
            o1, m1, (r1, c1), uv = res
            return dict(o1=o1.astype(np.float16).astype(np.float32), m1=m1, a1=a(r1, c1, 1.0), uv=uv)
        stop_evt = threading.Event()
        if not C.ORTHO_THREAD:
            res = one_m()
            if res is not None: f.update(res)
            return f
        box = {}

        def run():
            try:
                res = one_m()
                if res is not None: box["v"] = res
            except BaseException as e: box["e"] = e
        th_ = threading.Thread(target=run, daemon=True); th_.start(); f["_1m"] = (th_, box, stop_evt); return f

    @staticmethod
    def need1(f):
        """Wait for the 1 m template (built on a CPU thread during the search) and put it into f."""
        if "_1m" in f:
            item = f.pop("_1m")
            th_, box = item[0], item[1]
            th_.join()
            if "e" in box: raise box["e"]
            if "v" in box: f.update(box["v"])
        return f

    def tfeat(self, models, o, m):
        """Thermal features of each model on template (o, m): one structure-channel pass for both."""
        x = inputs(np.where(m, o, o[m].mean()), m, C.S_PX, sorted({md.cin for md in models}), dev)
        with torch.no_grad(), AC(): return [md.thermal(x[md.cin][None]).float()[0] for md in models]

    def find(self, f, prior, stop=None):
        g = SE.grid_of(f["m2"]); o, m = f["o2"], f["m2"]
        while g not in self.lev: g //= 2                                            # local tests on research maps without a coarse level
        for _ in range({2: 0, 4: 1, 8: 2}[g]): o, m = SE.tblock(o, m)
        L_ = self.lev[g]; v = L_["v"]; Hg, Wg = v.shape; a2 = f["a2"]; py, px = self.grid.yx(*prior)
        win = SE.dyn_win(a2, m.shape, float(g), Hg, Wg)
        wy = int(np.clip(round(py / g) - win[0] // 2, 0, Hg - win[0])); wx = int(np.clip(round(px / g) - win[1] // 2, 0, Wg - win[1]))
        (mA, FA), (mB, FB) = L_["pair"]
        pf_arrs = (v, FA, FB)
        pf_stop = threading.Event()
        pf = threading.Thread(target=lambda: [prefetch(a_, (wy, wy + win[0]), (wx, wx + win[1]), stop_evt=pf_stop) for a_ in pf_arrs], daemon=True); pf.start()
        try:
            tA, tB = self.tfeat((mA, mB), o, m)
            with torch.no_grad():
                for attempt in range(2):
                    try:
                        s = SE.fused_ncc(v, wy, wx, win, m, C.TOL[g], dev, ((0.5, FA, tA), (0.5, FB, tB)), C.SEARCH_TILE, stop)
                        break
                    except RuntimeError as e:
                        if attempt == 0 and CM.gpu_oom(e):
                            pf_stop.set(); pf.join()
                            free_gpu(trim_maps=False); drop_map_cache(("t1", "t2a", "t2b")); _trim_heap()
                        else:
                            raise
                if s is None: return [], None, g, dict(o=o, m=m, tA=None)          # out of time inside the search
                pk, gap, std = SE.peaks(s, *C.NMS[g]); del s
        finally:
            pf_stop.set(); pf.join()
        cands = [dict(y=g * (iy + wy) + a2[0], x=g * (ix + wx) + a2[1], ncc=val) for iy, ix, val in pk]
        return cands, std, g, dict(o=o, m=m, tA=tA if g < 8 else None)

    def rerank(self, f, cands, tA, stop=None):
        """Below 150 m (2 m grid): each candidate's NCC from model A's satellite branch run on the map crop alone."""
        o, m = f["o2"], f["m2"]; h, w = m.shape; a2 = f["a2"]; H, W = self.g2.shape; v2 = self.lev[2]["v"]
        Wt = torch.from_numpy(binary_erosion(m, iterations=3).astype(np.float32)).to(dev); nW = Wt.sum()
        Tz = (tA - (tA * Wt).sum((1, 2), keepdim=True) / nW) * Wt; Tz = Tz / Tz.pow(2).sum().sqrt().clamp(min=1e-6); out = []
        for c in cands:
            if stop is not None and stop(): return None                       # out of time: no answer
            ty, tx = int(round((c["y"] - a2[0]) / 2)), int(round((c["x"] - a2[1]) / 2)); crop = np.zeros((h, w), np.float32); vc = np.zeros((h, w), bool)
            a0, b0, a1, b1 = max(ty, 0), max(tx, 0), min(ty + h, H), min(tx + w, W)
            if a1 > a0 and b1 > b0: crop[a0 - ty:a1 - ty, b0 - tx:b1 - tx] = self.g2[a0:a1, b0:b1]; vc[a0 - ty:a1 - ty, b0 - tx:b1 - tx] = v2[a0:a1, b0:b1]
            fm = m & vc
            if fm.sum() < 0.5 * m.sum(): out.append(dict(c, ncc=-1.0)); continue
            fmt = torch.from_numpy(fm.astype(np.float32)).to(dev)
            with torch.no_grad(), AC(): S = self.MA.sat(inputs(crop, fm, C.S_PX, [14], dev)[14][None]).float()[0] * fmt
            Ws = Wt * fmt; ns = Ws.sum().clamp(min=1); Sz = (S - (S * Ws).sum((1, 2), keepdim=True) / ns) * Ws
            out.append(dict(c, ncc=float((Tz * Sz).sum() / Sz.pow(2).sum().sqrt().clamp(min=1e-6)), ncc_search=c["ncc"]))
        return out

    # ------------------------------------------------------------------ decision
    @staticmethod
    def score(cands, std, res, w, k):
        """Rule score of candidate k -> (S, ok, position)."""
        ncc = [c["ncc"] for c in cands]; c = cands[k]
        g = (ncc[k] - max([ncc[j] for j in range(len(ncc)) if j != k and np.hypot(cands[j]["y"] - c["y"], cands[j]["x"] - c["x"]) > 50], default=min(ncc))) / std
        m = res.get(k) or {}; ok = m.get("inliers", 0) > 0 and "y" in m and 0.85 <= m["scale"] <= 1.18 and abs(m["rot"]) <= 10 and np.hypot(m["y"] - c["y"], m["x"] - c["x"]) <= 64
        return w[0] * g + w[1] * (m["inliers"] if ok else 0), ok, ((m["y"], m["x"]) if ok else (c["y"], c["x"]))

    @classmethod
    def decide(cls, cands, std, res, w):
        best = None
        for k in range(len(cands)):
            S, ok, a = cls.score(cands, std, res, w, k)
            if best is None or S > best[0]: best = (S, k, ok, a)
        return best

    def lk(self, f, cands, g, sx, stop=None):
        """LK of model A's template features onto model A's g-m map features at every candidate; margin over the best > 50 m away."""
        o, m, T = sx["o"], sx["m"], sx["tA"]; h, w = m.shape; a2 = f["a2"]; P = 64 * 2 // g; v = self.lev[g]["v"]; Fm = self.lev[g]["pair"][0][1]; Hg, Wg = v.shape
        Mk = torch.from_numpy(binary_erosion(m, iterations=3).astype(np.float32)).to(dev); Rr = []
        tls = [((c["y"] - a2[0]) / g, (c["x"] - a2[1]) / g) for c in cands]
        with torch.no_grad(): Q = L.align_batch(Fm, v, T, Mk, tls, cap=C.LK_CAP, stop=stop)                       # all candidates at once (jashan, eb6d8e7)
        for c, tl, q in zip(cands, tls, Q):
            if q is None: continue
            pp, n0, n1 = q; y, x = L.drone(tl, pp, a2, h, w, g); rt = float(np.degrees(np.arctan2(pp[3], 1 + pp[2]))); sh = float(np.hypot(y - c["y"], x - c["x"]))
            if abs(pp[2]) <= 0.15 and abs(rt) <= 10 and sh <= 64: Rr.append((n1, float(y), float(x)))
        if not Rr or (stop is not None and stop()): return None
        b = max(Rr); far = [x[0] for x in Rr if np.hypot(x[1] - b[1], x[2] - b[2]) > 50]; mg = b[0] - max(far, default=min(x[0] for x in Rr))
        return (b[1], b[2]) if mg >= C.LK_TAU[g] else None

    # ------------------------------------------------------------------ frame
    def locate(self, path, r, t_start=None):
        """-> (lat, lon, confidence, stage) or None.  t_start: the row's start time for a retry (its stages keep the row's deadlines)."""
        self.info = {}; self._cands = []; t0 = time.time() if t_start is None else t_start
        try:
            out = self._locate(path, r, t_start)
            S, n = self.info.get("m_S"), self.info.get("m_inl", 0)
            sure = out is not None and S is not None and S >= C.EXIT_S and n >= C.EXIT_INL     # matcher answer past the early-exit bar
            self.info["pre_pv"] = list(out) if out else None
            if C.PHOTOVIEW and not (C.PV_GATE and sure):                        # Ashutosh's Photo-View on no-answer / tilted frames
                late = lambda: time.time() - t0 > C.T_LIMIT - C.T_STOP; t = time.time()
                pv = PV.run(self, self.cm["xoftr_hi"], path, r, self._cands, out[3] if out else "none", late)
                self.info["photoview_s"] = round(time.time() - t, 2)
                if pv is not None: out = pv
        finally:
            if C.CACHE_MODE == "drop":
                free_gpu(trim_maps=False); drop_map_cache(("t1", "t2a", "t2b"))
            elif C.CACHE_MODE == "tiered":
                free_gpu(trim_maps=False); ensure_mem_headroom(C.FREE_FLOOR_FRAME)
            else:
                free_gpu(trim_maps=True)
        if DUMP:
            try: open(DUMP, "a").write(json.dumps(dict(file=os.path.basename(path), ans=list(out) if out else None, **self.info), default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
            except Exception as e: print(f"dump failed: {e!r}", file=sys.stderr, flush=True)
        return out

    def _locate(self, path, r, t_start=None):
        t0 = time.time() if t_start is None else t_start; el = lambda: time.time() - t0; tm = {}; prior = (r["lat_sc"], r["lon_sc"]); low = r["alt"] < C.LOW_ALT

        def mark(k, t): tm[k] = round(el() - t, 2)

        late = lambda: el() > C.T_LIMIT - C.T_STOP                               # LK / MIND give up past this (a late answer is no_match anyway)

        def log(stage):
            if C.TIMING: print(f"  {os.path.basename(path)} grid {g} {stage} | " + " ".join(f"{k} {v}" for k, v in tm.items()), file=sys.stderr, flush=True)
        g = "-"
        t = el(); f = self.templates(r, G.load_thermal(path), prior); mark("ortho", t)
        try:
            if C.CACHE_MODE == "tiered":
                ensure_mem_headroom(C.FREE_FLOOR_FIND)
            t = el(); cands, std, g, sx = self.find(f, prior, late); mark("search", t); free_gpu()
            self.info.update(grid=g, std=std, cands=[dict(y=c["y"], x=c["x"], ncc=c["ncc"]) for c in cands], times=tm)
            if not cands: log("out of time in the search" if late() else "no candidates"); return None
            if low and g == 2:
                t = el(); cands = self.rerank(f, cands, sx["tA"], late); mark("rerank", t)
                if cands is None: log("out of time in the rerank"); return None
                if C.RERANK_SORT: cands = sorted(cands, key=lambda c: -c["ncc"])         # the matcher goes in rerank order (early exit sooner)
            self._cands = cands                                                     # for Photo-View (after the rerank, in matcher order)
            if (
                f["s1"] == 1
                and "_1m" in f
                and C.T_LIMIT < 100.0
                and (C.T_MATCH - el()) < C.MIN_1M_BUDGET
                and f["_1m"][0].is_alive()
                and all(x is not None for x in self.fine.get(2, (None, None)))
            ):
                item = f.pop("_1m")
                th_, stop_evt = item[0], (item[2] if len(item) > 2 else None)
                if stop_evt is not None: stop_evt.set()
                th_.join()
                f["o1"], f["m1"], f["a1"], f["s1"] = f["o2"], f["m2"], f["a2"], 2
            t = el(); self.need1(f); mark("ortho1", t)
            # croc's matching stage (Siddh's settings) on our candidates: below 150 m fine-tuned LoFTR (gap + inliers rule), then XoFTR;
            # from 150 m XoFTR (ft_best below 250 m, ft_ms_best above), then MINIMA-LoFTR; croc's inlier accept rules; no pose refit
            o1, m1, a1 = f["o1"], f["m1"], f["a1"]; P = CM.prep(o1, m1, C.stage2_margin(g), s1=f["s1"]); cs = cands[:C.STAGE2_K]; R = self.cm; g1 = self.fine[f["s1"]][0]
            ft = lambda c: CM.match_loftr(R["ft"], g1, a1, c, P, C.FT_FP16)
            mn = lambda c: CM.match_loftr(R["minima"], g1, a1, c, P, C.MATCH_FP16)
            wxo = R["xoftr_hi"] if r["alt"] >= C.XOFTR_HI_ALT else R["xoftr"]
            xo = lambda c: CM.match_xoftr(wxo, g1, a1, c, P)
            order = (("loftr_ft", ft), ("xoftr", xo)) if low else (("xoftr", xo), ("loftr", mn))
            kyla_acc = C.ACCEPT_MODE == "kyla"
            pv_res = C.PV_RESERVE if (C.PHOTOVIEW and C.T_LIMIT < 100.0) else 0.0
            lk_limit = C.T_LIMIT - C.T_STOP - pv_res
            hard_late_m = lambda: late() or (C.T_LIMIT < 100.0 and el() > lk_limit - 1.5)
            gaps = CM.cand_gaps(cands, std) if (low or kyla_acc) else None; late_m = lambda: el() > C.T_MATCH or late()
            rule_k = (dict(self.rule, rec=C.REC, early=(C.EXIT_S, C.EXIT_INL)) if low else dict(w=list(C.RULE_HIGH), tau=C.RULE_TAU, rec=C.REC, early=(C.EXIT_S, C.EXIT_INL))) if kyla_acc else None
            t = el(); best = src = None
            on_oom = (lambda: (drop_map_cache(("t1", "t2a")), _trim_heap())) if C.CACHE_MODE == "tiered" else None
            for idx, (kind, fn) in enumerate(order):
                best, rs_ = CM.run_stage(fn, cs, kind, late_m, rule_k or (self.rule if kind == "loftr_ft" else None), gaps, on_oom=on_oom, min_tries=1 if idx == 0 else 0, hard_late=hard_late_m); tm[f"m_{kind}"] = len(rs_)
                if best is not None: src = kind; break
            mark("match", t)
            if best is not None:
                q = None
                if C.POSE and "raw" in best and f.get("uv", (None,))[0] is not None and not late():
                    t = el(); q = PP.refine(r, *f["uv"], best["raw"], (best["y"], best["x"]), r["alt"]); mark("pose", t)
                    self.info["pose"] = None if q is None else [round(float(q[0] - best["y"]), 2), round(float(q[1] - best["x"]), 2)]
                self.info["m_S"] = None if best.get("S") is None else round(float(best["S"]), 3); self.info["m_inl"] = int(best["inliers"])
                log(src); return (*self.grid.latlon(*(q or (best["y"], best["x"]))), min(1.0, best["inliers"] / 50.0), src + ("+pose" if q else ""))
            if C.LK_TAU[g] is not None and el() < min(C.T_LK, lk_limit - 1.0):
                t = el(); t_lk0 = t
                lk_stop = lambda: late() or (C.T_LIMIT < 100.0 and (el() > lk_limit or el() - t_lk0 > C.LK_MAX_S))
                q = self.lk(f, cands, g, sx, lk_stop); mark("lk", t)
                if q: log("LK"); return (*self.grid.latlon(*q), 0.4, "LK")
            if el() < min(C.T_MIND, lk_limit - 0.5):
                if C.CACHE_MODE == "tiered":
                    ensure_mem_headroom(C.FREE_FLOOR_STAGE2)
                t_mind = el(); mg = q = None
                mind_stop = lambda: late() or (C.T_LIMIT < 100.0 and el() > lk_limit)
                for attempt in range(2):
                    try:
                        mg, q = MD.verify_gpu(*self.fine[f["s1"]], dict(o1=f["o1"], m1=f["m1"], a1=f["a1"], s1=f["s1"]), cands, g, mind_stop)
                        break
                    except RuntimeError as e:
                        if not CM.gpu_oom(e): raise
                        if attempt == 0:
                            free_gpu(trim_maps=False); drop_map_cache(("t1", "t2a", "t2b")); _trim_heap()
                        else:
                            mg, q = None, None; break
                mark("mind", t_mind)
                if mg is not None and mg >= C.MIND_TAU[g]: log("MIND"); return (*self.grid.latlon(*q), 0.3, "MIND")
            log("none"); return None
        finally:
            if "_1m" in f:
                item = f.pop("_1m")
                th_, stop_evt = item[0], (item[2] if len(item) > 2 else None)
                if stop_evt is not None: stop_evt.set()
                th_.join()
