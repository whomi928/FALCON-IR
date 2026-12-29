#!/bin/bash
# Build preprocess/ for a map on the laptop GPU (numpy structure channels + bf16 networks, as the research maps), to copy to the device.
# Needs a Python with torch (CUDA), rasterio, pyproj, scipy, opencv (set PY=<python> to choose one; default python3).
# Usage: preprocess_laptop.sh <map dir with the GeoTIFF(s)> <out preprocess dir>   (about 5 GB for a 21 x 22 km map)
set -e; [ $# -eq 2 ] || { echo "usage: $0 <map dir> <out dir>"; exit 1; }
P=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-python3}; R=$(mktemp -d); mkdir -p "$2"
ln -s "$(readlink -f "$1")" $R/map; ln -s $P/models $R/models
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FALCON_DATA=$R FALCON_PRE="$(readlink -f "$2")" $PY -u $P/code/preprocess
rm -rf $R; find $P -name __pycache__ -prune -exec rm -rf {} +
