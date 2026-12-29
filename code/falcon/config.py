"""Settings of the ashuxcrocxkyla pipeline: kyla's search (research exp. 30 + exp. 31 window rule), croc's matching, Photo-View.
Nothing here was fitted on d1 or Pokhran.  FALCON_DATA moves the /data root for local tests."""
import math, os

DATA = os.environ.get("FALCON_DATA", "/data")
MAP, MODELS, PRE, IMAGES = f"{DATA}/map", f"{DATA}/models", f"{DATA}/preprocess", f"{DATA}/dataset/images"
PRE = os.environ.get("FALCON_PRE", PRE)                         # laptop preprocessing: write somewhere else, then copy to the device

# Search models (models/).  2 m and 4 m grids: A + two-scale shared-trunk CNN; 8 m grid: the scale-fine-tuned pair.
M_A, M_B, M_A8, M_B8 = "sf_struct_20kdrop.pt", "sf_marm.pt", "sf_gsd_20kdrop.pt", "sf_gsd_struct.pt"
M_MINIMA, M_FT = "minima_loftr.ckpt", "loftr_ft_step3000.ckpt"
S_PX = 24                       # local-mean sigma of the structure channels, px on every grid (template and map)
TILE, OVERLAP = 1024, 96        # map features in tiles, as the research feature files

# Grid of a frame: the finest of 2 / 4 / 8 m whose template long side is <= TBIG px (8 m when the 4 m template would exceed it).
TBIG = 1000
# Dynamic window (exp. 31): centred on the prior, half side = R_PRIOR + MARGIN + the template's largest extent from the drone point,
# rounded up to an even 2-3-5-smooth size, capped at the map.
R_PRIOR, W_MARGIN = 5000.0, 600.0
TOL = {2: 0.0, 4: 0.01, 8: 0.01}                   # placements may cover this fraction of map no-data (4 / 8 m: block-min validity specks)
NMS = {2: (10, 25), 4: (5, 13), 8: (3, 7)}         # peak suppression radii, px: first peak, then the rest (50 m)
TOP_K = 10
def _integrated():
    try:
        import torch; return torch.cuda.is_available() and torch.cuda.get_device_properties(0).is_integrated
    except Exception: return False
def _ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (2 ** 30)
    except (ValueError, OSError, AttributeError):
        return 0.0


def _use_full_gpu_batch(integrated, ram_gb):
    """Use un-tiled full-window FFT and larger LK/channel batches on discrete GPUs or >=12 GiB integrated GPUs (Orin NX)."""
    return (not integrated) or (math.isfinite(ram_gb) and ram_gb >= 12.0)


_RAM_GB = _ram_gb()
_FULL_BATCH = _use_full_gpu_batch(_integrated(), _RAM_GB)
# GPU memory on a Jetson (shared with the CPU): search FFTs in window tiles of about SEARCH_TILE px a side (0 = whole window), LK in
# groups of at most LK_CAP window values.  Both change only memory and speed; scores the same up to float rounding.
# On 15 W Orin NX, 4096 / ch=1 avoids large single-shot FFT bandwidth saturation (-2.25 s mean, -10.68 s max vs 0 / ch=4).
SEARCH_TILE = int(os.environ.get("FALCON_SEARCH_TILE", 4096 if _integrated() else 0))
LK_CAP = float(os.environ.get("FALCON_LK_CAP", 2.4e7 if _FULL_BATCH else 6e6))
SEARCH_CH = int(os.environ.get("FALCON_SEARCH_CH", 1 if _integrated() else 4))   # map channels per FFT block (memory only; same result); 1 on a Jetson

# Accept rule S = w_gap * gap + w_inl * inliers >= 1
RULE_HIGH = (1.3537426337053484, 0.05202570802947984)   # locked rule, 150 m and up, every grid (gsd_thresholds.json: 4 and 8 m unchanged)
RULE_LOW = (0.9388440959240705, 0.01235181072281988)    # below 150 m, fine-tuned LoFTR (ft_rule_fusemarm.json, fitted on city1)
RULE_TAU, LOW_ALT = 1.0, 150.0
# LK margin: 0.082 fitted on the Thermal-UAV calibration frames (experiment 15).  The earlier 0.05 was read off d1 ("d1-only
# diagnostic, threshold not fitted") and then preferred over 0.082 by a d1 comparison (experiment 16).  8 m: LK off (fitted on
# city1 / village1, gsd_thresholds.json).
LK_TAU = {2: 0.082, 4: 0.082, 8: None}
MIND_TAU = {2: 0.044949260310449636, 4: 0.044949260310449636, 8: 0.044949260310449636}

MINIMA_THR, FT_THR, FT_COV = 0.2, 0.1, 0.5
MATCH_FP16 = os.environ.get("FALCON_FP16", "1") == "1"         # MINIMA in fp16 (checked in exp. 10)
FT_FP16 = os.environ.get("FALCON_FT_FP16", "1") == "1"         # fine-tuned LoFTR in fp16; attention and coarse / fine matching stay fp32 (jashan, eb6d8e7)
NET_FP16 = os.environ.get("FALCON_NET_FP16", "1") == "1"       # search CNNs (thermal side, rerank crops) in fp16 instead of bf16 (jashan, eb6d8e7)
# Matcher early exit (jashan, eb6d8e7): stop matching once the best candidate so far passes the checks with S >= EXIT_S and >= EXIT_INL inliers.
EARLY_EXIT = os.environ.get("FALCON_EARLY_EXIT", "1") == "1"; EXIT_S, EXIT_INL = 1.8, 35


def _num_val(val, default, min_val=0.0, strict_gt=False):
    try:
        v = float(val)
        ok = math.isfinite(v) and (v > min_val if strict_gt else v >= min_val)
        return v if ok else default
    except (TypeError, ValueError):
        return default


def _pos_float(val, default):
    return _num_val(val, default, 0.0, strict_gt=True)


def _nonneg_float(val, default):
    return _num_val(val, default, 0.0, strict_gt=False)


def _o1_cap(integrated, ram_gb, env=os.environ):
    raw = (env.get("FALCON_O1_CAP") or "").strip()
    if raw:
        try:
            v = float(raw)
            return 0.0 if (not math.isfinite(v) or v <= 0.0) else v
        except ValueError:
            return 0.0
    if not integrated:
        return 0.0
    if not math.isfinite(ram_gb) or ram_gb <= 0.0:
        return 40_000_000.0
    frac = _pos_float(env.get("FALCON_O1_RAM_FRAC"), 0.085)
    return float(int((frac * ram_gb * (2 ** 30)) / 17.0))


def _mem_floor(frac, env_key, default_mb, ram_gb, env=os.environ):
    raw = (env.get(env_key) or "").strip()
    if raw:
        try:
            v = float(raw)
            if math.isfinite(v) and v >= 0.0:
                return v
        except ValueError:
            pass
    return round(ram_gb * 1024.0 * frac, 1) if (math.isfinite(ram_gb) and ram_gb > 0.0) else float(default_mb)


# Seconds into a frame: stop matching / start no LK / start no MIND / hard answer.  Midterm values; re-check on the Orin NX.
# Coarse fine template: 1 m ortho exceeding hardware-proportional O1_CAP uses 2 m ortho against 2 m map; 0 turns it off.
O1_CAP = _o1_cap(_integrated(), _RAM_GB)
MIN_1M_BUDGET = _pos_float(os.environ.get("FALCON_MIN_1M_BUDGET"), 5.5)
# LK and MIND stop, with no answer, once a frame is within T_STOP s of T_LIMIT (leaving headroom for in-flight work + free_gpu/drop_map_cache tail)
T_STOP = float(os.environ.get("FALCON_T_STOP", "2.0"))
PV_RESERVE = _nonneg_float(os.environ.get("FALCON_PV_RESERVE"), 3.5)
LK_MAX_S = _nonneg_float(os.environ.get("FALCON_LK_MAX_S"), 5.0)
T_MATCH, T_LK, T_MIND, T_LIMIT = (float(x) for x in os.environ.get("FALCON_TIMES", "18,21,22,28.5").split(","))
TIMING = os.environ.get("FALCON_TIMING", "1") == "1"            # per-stage seconds on stderr
# Speed switches (falcon_marm_dynwin_lat2); 0 turns each off.  Exact: PREFETCH, VALID1_GRAY (only with meta.json valid1_is_gray_pos,
# written by tools/check_valid1.py), ORTHO_THREAD.  Float rounding only: FALCON_LK_NO_J (lk.py), FALCON_MIND_FAST_FFT (mind.py),
# FALCON_LG_F32 (model.py).  Changes the matcher's order: RERANK_SORT.
PREFETCH = os.environ.get("FALCON_PREFETCH", "1") == "1"
# Exact (no effect on values): PREFETCH_COLS prefetches only the search window's columns instead of whole map rows; DROP_MAP_CACHE
# drops the map files' page cache at the end of each frame (on by default on a Jetson, where it takes the memory the GPU shares).
PREFETCH_COLS = os.environ.get("FALCON_PREFETCH_COLS", "1") == "1"
# The search score map's std in row blocks (search.finite_std) instead of s[isfinite(s)].std(), whose boolean index takes about
# 0.5 GB at once on a 2 m window; same value up to float rounding.  0 = the old line.
STD_BLOCKS = os.environ.get("FALCON_STD_BLOCKS", "1") == "1"
def _resolve_cache_mode(integrated, ram_gb, env=os.environ):
    mode = env.get("FALCON_CACHE_MODE", "").strip()
    if mode:
        if mode not in ("keep", "tiered", "drop"):
            raise ValueError(f"invalid FALCON_CACHE_MODE: {mode!r}")
        return mode
    legacy = env.get("FALCON_DROP_MAP_CACHE", "").strip()
    if legacy in ("0", "1"):
        return "keep" if legacy == "0" else "drop"
    return "tiered" if (integrated and 0.0 < ram_gb < 12.0) else "keep"


CACHE_MODE = _resolve_cache_mode(_integrated(), _RAM_GB)
DROP_MAP_CACHE = CACHE_MODE == "drop"
FREE_FLOOR_FIND = _mem_floor(0.175, "FALCON_FREE_FLOOR_FIND", 1350.0, _RAM_GB)
FREE_FLOOR_STAGE2 = _mem_floor(0.155, "FALCON_FREE_FLOOR_STAGE2", 1200.0, _RAM_GB)
FREE_FLOOR_FRAME = _mem_floor(0.170, "FALCON_FREE_FLOOR_FRAME", 1300.0, _RAM_GB)
FREE_FLOOR_T2A = _mem_floor(0.135, "FALCON_FREE_FLOOR_T2A", 1050.0, _RAM_GB)
FREE_FLOOR_EMERG = _mem_floor(0.115, "FALCON_FREE_FLOOR_EMERG", 900.0, _RAM_GB)
VALID1_GRAY = os.environ.get("FALCON_VALID1_GRAY", "1") == "1"
ORTHO_THREAD = os.environ.get("FALCON_ORTHO_THREAD", "1") == "1"
RERANK_SORT = os.environ.get("FALCON_RERANK_SORT", "1") == "1"

GRID = None   # research grids for the equivalence tests only (tools/); None = the map's own bounds

# --- croc's matching stage (branch croc, Siddh's command), replacing our matcher and accept rule (falcon_kyla_crocmatch) ---
M_XOFTR, M_XOFTR_HI, XOFTR_HI_ALT = "xoftr_ft_best.ckpt", "xoftr_ft_ms_best.ckpt", 250.0
FT_RULE = "ft_rule_fusemarm.json"                # below 150 m: w_gap gap + w_inl inliers >= tau for the fine-tuned LoFTR
MARGIN, LONG, RANSAC_M, RANSAC_FLOOR, CLAHE = 64, 640, 5.0, 3.0, (2.0, 8)
XOFTR_THR, XOFTR_FINE, COV = 0.3, 0.1, 0.5
LOFTR_GATE = (0.88, 1.14, 10.0, 64.0); XOFTR_GATE = (0.88, 1.12, 10.0, 64.0)
ACCEPT = {"loftr_ft": (16, 14, 1.8), "xoftr": (15, 14, 1.7), "loftr": (16, 14, 1.8)}
STAGE2_K = 10
XOFTR_FP16 = os.environ.get("FALCON_XOFTR_FP16", "0") == "1"
XOFTR_HALF = os.environ.get("FALCON_XOFTR_HALF", "1") == "1"   # XoFTR model and inputs in fp16 with the *_fp16.ckpt files (shaurya branch); 0 = fp32 as croc
MIND_PX, MIND_MAX = 256, 2000                    # (croc's MIND-SSC is not used here: our MIND verifier stays)
# Photo-View (Ashutosh, branch ashutosh): the map rendered into the raw camera view, XoFTR + PnP, on no-answer / tilted frames
PHOTOVIEW = os.environ.get("FALCON_PHOTOVIEW", "1") == "1"
PV_MAX_DYAW = float(os.environ.get("FALCON_PV_MAX_DYAW", "15.0"))
PV_MAX_RMS = float(os.environ.get("FALCON_PV_MAX_RMS", "6.0"))
# Pose polish (lever 3, kyla's pose.refine): a matcher answer is refitted as the camera centre from its RANSAC inliers taken back
# to raw image pixels, yaw / position / height solved with pitch and roll from the metadata; kept if <= 40 m away and 0.7-1.5 x alt
POSE = os.environ.get("FALCON_POSE", "1") == "1"
# Stage-2 margin and shift cap scaled with the search grid (croc's stage2_margin_for_g_step): max(64, 32 * g_step) m, g_step = grid / 2
# -> 2 / 4 m grids 64 m (unchanged), 8 m grid 128 m.  On by default (stitched map, Pokhran: dev +1752 vs +1741, all +3541 vs +3536, 0 wrong); FALCON_MARGIN_G=0 turns it off.
MARGIN_G = os.environ.get("FALCON_MARGIN_G", "1") == "1"
def stage2_margin(g): return max(MARGIN, 32 * int(g // 2)) if MARGIN_G else MARGIN
# Matcher acceptance.  "kyla" (default): kyla's gap + inliers rule for every matcher (below 150 m the city1 rule 0.939 gap +
# 0.0124 inliers; from 150 m the locked 1.354 gap + 0.052 inliers; accept at >= 1).  "croc": croc's inlier rules from 150 m
# (>= 14-16 inliers, 1.7-1.8 x the rival > 50 m away), the city1 rule below 150 m (the earlier +3541 settings).
ACCEPT_MODE = os.environ.get("FALCON_ACCEPT", "kyla")
# REC (Ashutosh's "distant-inlier exclusivity"): in the kyla rule, count a candidate's inliers minus 0.5 x those of the best passing
# candidate > 100 m away.  Off by default: stitched Pokhran +3549 off vs +3552 on (same frames, before the Photo-View tilt fix);
# the 0.5 and 100 m were never tuned.
REC = os.environ.get("FALCON_REC", "0") == "1"
# Photo-View only on ambiguous frames (off by default, never measured): skip it when the matcher's answer already clears the
# early-exit bar (kyla rule score S >= EXIT_S and >= EXIT_INL inliers).
PV_GATE = os.environ.get("FALCON_PV_GATE", "0") == "1"
# Photo-View's shift limit scaled with the grid like croc-mogger (64 m on 2 / 4 m, 128 m on 8 m, the matcher's margin); 0 = Ashutosh's
# fixed 64 m.  On: Pokhran's 100 8 m-grid frames +471 vs +465 (one more answer, 0 wrong); other grids and Dahisar unaffected.
PV_SHIFT_G = os.environ.get("FALCON_PV_SHIFT_G", "1") == "1"
