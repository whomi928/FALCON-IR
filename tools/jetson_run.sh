#!/bin/bash
# One harness run on the Jetson, in tmux: drops the page cache first (CUDA on a Jetson counts only truly free memory; with a full
# page cache the TensorRT build finds a few MB and falls back to torch), then runs harness/evaluate.py in a detached tmux session,
# with tegrastats logging memory / GPU load beside it.  Everything lands in ~/falcon/runs/<name>_<time>/.
#
# Usage:  tools/jetson_run.sh <name> <dataset dir> <preprocess dir> [more evaluate.py args, e.g. --limit 20]
#   e.g.  tools/jetson_run.sh pk_trt ~/falcon/pkdev ~/falcon/preprocess_pk --limit 20
# Then:   tmux attach -t falcon_<name>      (detach again with Ctrl-b d; the run keeps going)
# Env:    KIT (default ~/falcon/team_kit), IMAGE (falcon:trt), MAP (~/falcon/map_stub), RUNS (~/falcon/runs),
#         POWER (default "any": adds --any-power-mode, right for an Orin Nano at mode 0 = 15 W; POWER=strict drops it)
# sudo asks for your password once, for the cache drop only.
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,12p "$0"; exit 1; }
NAME=$1; DATA=$(readlink -f "$2"); PRE=$(readlink -f "$3"); shift 3; EXTRA=("$@")
PKG=$(cd "$(dirname "$0")/.." && pwd); KIT=${KIT:-~/falcon/team_kit}; IMAGE=${IMAGE:-falcon:trt}; MAP=${MAP:-~/falcon/map_stub}; RUNS=${RUNS:-~/falcon/runs}
OUT=$RUNS/${NAME}_$(date +%m%d_%H%M); S=falcon_$NAME
command -v tmux >/dev/null || { echo "tmux is not installed: sudo apt install tmux"; exit 1; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not found: build it with base/build.sh starter-arm64 --context $PKG --tag $IMAGE"; exit 1; }
for d in "$DATA/images" "$DATA/metadata.csv" "$PRE/meta.json" "$KIT/harness/evaluate.py" "$MAP"; do [ -e "$d" ] || { echo "missing: $d"; exit 1; }; done
tmux has-session -t "$S" 2>/dev/null && { echo "tmux session $S is still running (tmux attach -t $S, or tmux kill-session -t $S)"; exit 1; }
mkdir -p "$RUNS"
echo "== dropping the page cache (sudo)"; free -h | sed -n 1,2p
sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'; free -h | sed -n 2p
for f in /sys/block/nvme*/queue/io_timeout; do
  [ -e "$f" ] && echo 5000 | sudo -n tee "$f" >/dev/null 2>&1 || true
done
for f in /sys/block/nvme*/queue/read_ahead_kb; do
  [ -e "$f" ] && echo 256 | sudo -n tee "$f" >/dev/null 2>&1 || true
done
[ -e /sys/module/pcie_aspm/parameters/policy ] && echo performance | sudo -n tee /sys/module/pcie_aspm/parameters/policy >/dev/null 2>&1 || true
if command -v nvme >/dev/null 2>&1; then
  timeout 3 sudo -n nvme set-feature /dev/nvme0 -f 0x0c -v 0 >/dev/null 2>&1 || true
  timeout 3 sudo -n nvme set-feature /dev/nvme0 -f 0x02 -v 0 >/dev/null 2>&1 || true
fi
[ "${POWER:-any}" = strict ] && PW=() || PW=(--any-power-mode)
help_out=$(python3 "$KIT/harness/evaluate.py" --help 2>&1 || true)
if [ "$(nproc)" -ge 4 ] && [[ "$help_out" == *"--cpuset-cpus"* ]]; then
  EXTRA=(--cpuset-cpus="1-$(($(nproc) - 1))" "${EXTRA[@]}")
fi
CMD=(python3 harness/evaluate.py --image "$IMAGE" --code "$PKG/code" --models "$PKG/models" --preprocess "$PRE" --map "$MAP" --dataset "$DATA" --out "$OUT" "${PW[@]}" "${EXTRA[@]}")
printf -v Q '%q ' "${CMD[@]}"
tmux new-session -d -s "$S" -n run -c "$KIT"
tmux new-window -d -t "$S" -n tegrastats "mkdir -p '$OUT' && tegrastats --interval 5000 | tee '$OUT.tegrastats.log'"
# stall diagnosis: vmstat every second (si/so = swap in/out, bi = blocks read, wa = I/O wait), /proc/vmstat counters every 5 s
# (pgmajfault = page faults that read the disk, pswpin = pages swapped in), kernel messages (NvMap / OOM), all with timestamps
tmux new-window -d -t "$S" -n vmstat "vmstat -t -w 1 > '$OUT.vmstat.log'"
tmux new-window -d -t "$S" -n procvm "while :; do echo \"== \$(date +%H:%M:%S)\"; grep -E '^(pgmajfault|pswpin|pswpout|pgfault|pgscan_direct|allocstall|compact_stall|nr_free_pages|nr_file_pages|nr_mapped)' /proc/vmstat; sleep 5; done > '$OUT.procvmstat.log'"
tmux new-window -d -t "$S" -n dmesg "sudo -n dmesg -wT > '$OUT.dmesg.log' 2>&1 || dmesg -wT > '$OUT.dmesg.log' 2>&1"
tmux send-keys -t "$S:run" "$Q 2>&1 | tee '$OUT.log'; echo; echo \"== finished \$(date +%H:%M), log $OUT.log\"; for w in tegrastats vmstat procvm dmesg; do tmux kill-window -t '$S:'\$w 2>/dev/null; done" C-m
echo "== started in tmux session $S: tmux attach -t $S"
echo "   output $OUT/, harness log $OUT.log, memory log $OUT.tegrastats.log, stall logs $OUT.{vmstat,procvmstat,dmesg}.log"
