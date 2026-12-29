"""Check, on the whole preprocessed map, that valid1 == (gray1 > 0), and record it in meta.json ("valid1_is_gray_pos": true / false).
With true, the package reads validity at 1 m from gray1 instead of valid1 (FALCON_VALID1_GRAY, same values, less page cache).
Run once per preprocess folder, outside the container:  python3 tools/check_valid1.py <preprocess dir>"""
import json, os, sys
import numpy as np

pre = sys.argv[1]; g = np.load(f"{pre}/gray1.npy", mmap_mode="r"); v = np.load(f"{pre}/valid1.npy", mmap_mode="r"); assert g.shape == v.shape
bad = 0; tiny = 0
for y in range(0, g.shape[0], 1024):
    a = np.asarray(g[y:y + 1024]); b = np.asarray(v[y:y + 1024]); bad += int(((a > 0) != b).sum()); tiny += int(((a == 0) & b).sum())
ok = bad == 0; mp = f"{pre}/meta.json"; j = json.load(open(mp)); j["valid1_is_gray_pos"] = ok
tmp = mp + ".tmp"; json.dump(j, open(tmp, "w"), indent=1); os.replace(tmp, mp)
print(f"{pre}: {bad} pixels differ ({tiny} valid but gray 0) -> valid1_is_gray_pos = {ok}")
