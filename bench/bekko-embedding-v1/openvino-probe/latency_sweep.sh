#!/bin/bash
# Latency sweep: one shape PER PROCESS (ru_maxrss is process-wide, so shapes
# must not share a process), each runtime separately (AGENTS.md: one model
# session per process -- the box has ~2 GB headroom).
#
# ORT is re-measured here rather than trusting the committed 774/663/4930/1158/8107
# baselines, so the speedup is same-session and not a hardware-drift artefact.
# The committed numbers are still printed in the report as the historical anchor.
#
# Never `set -e`: one failed shape must be recorded, not kill the sweep.
set -u
cd "$(dirname "$0")" || exit 1
OUT=latency.jsonl
: > "$OUT"

SHAPES="28x160 32x128 32x512 8x700 32x700"
PY=/tmp/opencode/bekko-ov-venv/bin/python

for rt in ov ort; do
  for s in $SHAPES; do
    echo "--- $rt $s ---"
    free -m | awk 'NR==2 {printf "  free: %s MB avail\n", $7}'
    env -u ORT_DYLIB_PATH timeout 1800 "$PY" latency.py --runtime "$rt" --shape "$s" \
        --reps 3 --out "$OUT" 2>>"latency_${rt}.err"
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "{\"runtime\":\"$rt\",\"shape\":\"$s\",\"error\":\"exit $rc\"}" >> "$OUT"
      echo "  FAILED exit $rc"
    fi
  done
done
echo "=== done, $OUT ==="
