#!/bin/bash
# Copy a laptop-built preprocess/ folder to the device (the Jetson does not rebuild it: same values as the laptop, no OOM there).
# Symlinks are copied as the files they point to.  You type the SSH password; nothing is stored.
# Usage: push_preprocess.sh <local preprocess dir> <user@jetson:/path/to/submission/preprocess>
set -e; [ $# -eq 2 ] || { echo "usage: $0 <local preprocess dir> <user@host:/path/preprocess>"; exit 1; }
python3 - "$1" <<'PY'
import json, os, sys
d = sys.argv[1]; need = ["meta.json"] + [f"{n}.npy" for n in ("gray1", "valid1", "gray2", "valid2", "valid4", "valid8", "feat2_A", "feat2_B", "feat4_A", "feat4_B", "feat8_A8", "feat8_B8")]
miss = [n for n in need if not os.path.exists(f"{d}/{n}")]; assert not miss, f"missing in {d}: {miss}"
print("preprocess complete:", json.load(open(f"{d}/meta.json")), f"{sum(os.path.getsize(f'{d}/{n}') for n in need) / 2 ** 30:.2f} GB")
PY
rsync -avhL --progress "$1"/ "$2"/
