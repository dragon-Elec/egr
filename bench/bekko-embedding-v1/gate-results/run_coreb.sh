#!/usr/bin/env bash
# Driver: CoREB v2603 T2C python-cosine for both bi-encoders, ONE model per
# process, explicit timeout, per-run rc, stderr kept.
set -u
PY=/tmp/opencode/bekko-probe/venv/bin/python
HERE="$(cd "$(dirname "$0")" && pwd)"
cd /media/ray/data/maintainance/basic-RE/egr || exit 1
rc_all=0
for model in bekko f2llm; do
  echo "=== coreb / $model ==="
  timeout 1800 env -u ORT_DYLIB_PATH "$PY" "$HERE/coreb_bigate.py" --model "$model" \
    2> "$HERE/coreb_${model}.err"
  rc=$?
  echo "rc=$rc"
  [ "$rc" -ne 0 ] && rc_all=1
  tail -3 "$HERE/coreb_${model}.err" 2>/dev/null || true
done
echo "ALL_RC=$rc_all"
exit $rc_all
