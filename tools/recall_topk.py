"""Local test: recall of the package's search (dynamic window, 2 / 4 / 8 m grid, fused pair) at top-10 ... top-100, before any matching:
share of dev frames with a candidate within 8 sigma of the truth.  By altitude band and grid too.
Usage: FALCON_DATA=<root with preprocess/, models/> python recall_topk.py <devset dir> <out txt> [label]"""
import csv, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import numpy as np
from falcon import config as C
C.TOP_K = 100
from falcon import matcher as M
M.load = lambda: None
from falcon import pipeline as PL, geom as G, search as SE
SE.peaks.__defaults__ = (100,)

ds, out = sys.argv[1], sys.argv[2]; lab = sys.argv[3] if len(sys.argv) > 3 else ds; rows = list(csv.DictReader(open(f"{ds}/metadata.csv"))); idx = json.load(open(f"{ds}/index.json"))
pl = PL.Pipeline(); NUM = ("lat_sc", "lon_sc", "alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2")
KS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100); rec = []; t0 = time.time()
for n, (row, ix) in enumerate(zip(rows, idx)):
    r = {k: float(row[k]) for k in NUM}; prior = (r["lat_sc"], r["lon_sc"]); ty, tx = pl.grid.yx(float(row["lat_gtruth"]), float(row["lon_gtruth"]))
    f = pl.templates(r, G.load_thermal(f"{ds}/images/{row['filename']}"), prior); c, std, g, sx = pl.find(f, prior); PL.free_gpu()
    d = [np.hypot(q["y"] - ty, q["x"] - tx) / ix["sig"] for q in c]; rec.append((r["alt"], g, next((k + 1 for k, v in enumerate(d) if v <= 8), 10 ** 6), len(c)))
    if n % 50 == 0: print(f"{n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
A = np.array(rec, float); L = [f"recall_topk.py {lab}: {len(rec)} dev frames, package search (dynamic window), truth <= 8 sigma within the top-k", "set              n  " + " ".join(f"top{k:<4d}" for k in KS)]
for name, sel in (("all", A[:, 0] >= 0), ("alt < 150 m", A[:, 0] < 150), ("150-250 m", (A[:, 0] >= 150) & (A[:, 0] < 250)), ("250-1000 m", (A[:, 0] >= 250) & (A[:, 0] < 1000)),
                  ("1000 m and up", A[:, 0] >= 1000), ("grid 2 m", A[:, 1] == 2), ("grid 4 m", A[:, 1] == 4), ("grid 8 m", A[:, 1] == 8)):
    if sel.sum(): L.append(f"{name:15s} {int(sel.sum()):3d}  " + " ".join(f"{(A[sel, 2] <= k).mean():7.1%}" for k in KS))
print("\n".join(L)); open(out, "a").write("\n".join(L) + "\n\n")
