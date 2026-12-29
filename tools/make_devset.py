"""Local test set from the DEV half of a map's frames only: lat_sc / lon_sc replaced by the seeded simulated 5 km prior (the kit's dev
rows have lat_sc = truth).  Writes <out>/metadata.csv (keeps the ground-truth columns for local scoring: keep it out of the repo),
<out>/images (symlinks) and <out>/index.json (row -> frame index, sigma).
Usage: python3 make_devset.py <metadata.csv> <images dir> <prior pkl> <split json> <out dir>"""
import csv, json, os, pickle, sys

md, im, pk, sp, out = sys.argv[1:6]; os.makedirs(f"{out}/images", exist_ok=True)
P = pickle.load(open(pk, "rb"))["frames"]; R = list(csv.DictReader(open(md))); dev = sorted(json.load(open(sp))["dev"]); assert len(P) == len(R)
keys = list(R[0]); idx = []
with open(f"{out}/metadata.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader()
    for i in dev:
        r = dict(R[i], lat_sc=repr(float(P[i]["prior"][0])), lon_sc=repr(float(P[i]["prior"][1]))); w.writerow(r); idx.append(dict(i=i, file=r["filename"], sig=float(P[i]["sig"])))
        if not os.path.lexists(f"{out}/images/{r['filename']}"): os.symlink(os.path.abspath(f"{im}/{r['filename']}"), f"{out}/images/{r['filename']}")
json.dump(idx, open(f"{out}/index.json", "w")); print(len(dev), "dev rows ->", out)
