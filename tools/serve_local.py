"""The serve protocol without Docker: sends each metadata row with only that image in images/, times the answer, writes results.csv.
Usage: FALCON_DATA=<root> python serve_local.py <code/run> <metadata.csv> <source images> <out folder> [limit]"""
import csv, os, subprocess, sys, time

run, md, src, out = sys.argv[1:5]; lim = int(sys.argv[5]) if len(sys.argv) > 5 else None; root = os.environ["FALCON_DATA"]; im = f"{root}/dataset/images"; os.makedirs(out, exist_ok=True); os.makedirs(im, exist_ok=True)
for n in os.listdir(im): os.remove(f"{im}/{n}")
drop = ("lat_gtruth", "lon_gtruth"); R = list(csv.DictReader(open(md))); keys = [k for k in R[0] if k not in drop]; R = R[:lim] if lim else R
p = subprocess.Popen([sys.executable, run, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{out}/serve.stderr.log", "w"), text=True, bufsize=1)
t0 = time.time()
for l in iter(p.stdout.readline, ""):
    if l.strip() == "READY": break
print("READY", round(time.time() - t0, 1), flush=True); p.stdin.write(",".join(keys) + "\n"); T = []
with open(f"{out}/results.csv", "w") as f:
    f.write("filename,status,lat,lon,confidence\n")
    for n, r in enumerate(R):
        os.symlink(os.path.realpath(f"{src}/{r['filename']}"), f"{im}/{r['filename']}"); t = time.time(); p.stdin.write(",".join(r[k] for k in keys) + "\n"); p.stdin.flush()
        for l in iter(p.stdout.readline, ""):
            if l.startswith(f"RESULT,{r['filename']},"): break
        T.append(time.time() - t); q = l.strip().split(","); f.write(",".join(q[1:]) + "\n"); f.flush(); os.remove(f"{im}/{r['filename']}")
        if n % 25 == 0: print(n, f"mean {sum(T) / len(T):.1f}s max {max(T):.1f}s", flush=True)
p.stdin.close(); p.wait(); print("done", len(R), f"mean {sum(T) / len(T):.1f}s max {max(T):.1f}s", flush=True)
