#!/usr/bin/env bash
# Driver: run the bi-encoder gate strata sequentially, ONE model per process.
# Per-run: explicit timeout, per-run rc recorded, stderr never discarded.
# Usage: run_all.sh bekko|f2llm
set -u
MODEL="$1"
PY=/tmp/opencode/bekko-probe/venv/bin/python
HERE="$(cd "$(dirname "$0")" && pwd)"
cd /media/ray/data/maintainance/basic-RE/egr || exit 1

rc_all=0
for ds in cosqa probe soqa; do
  echo "=== $MODEL / $ds ==="
  timeout 1800 env -u ORT_DYLIB_PATH "$PY" "$HERE/run_bigate.py" --model "$MODEL" --dataset "$ds" \
    2> "$HERE/run_${MODEL}_${ds}.err"
  rc=$?
  echo "rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
  tail -3 "$HERE/run_${MODEL}_${ds}.err" 2>/dev/null || true
done
echo "ALL_RC=$rc_all"
exit $rc_all
