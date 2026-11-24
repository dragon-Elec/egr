#!/bin/bash
# Paired hs1 judge measurement: ORT vs burn-Vulkan, daemon-served, identical
# query/corpus/k. One daemon per arm, killed between arms, RSS + VRAM read from
# /proc and sysfs at a defined point (after warm-up, before the measured runs).
set -u
VK=/media/ray/data/scratch/egr-target/release/egr
ROOT=/tmp/opencode/idx-probe
# `quick` walks its <PATH> argument and never reads an index, so the tree to
# walk is probe/corpus; --root is irrelevant to it.
CORPUS=probe/corpus
Q="where are chunk boundaries decided"
K=8
SOCK=/run/user/1000/egr/daemon.sock
export -n EGR_SOCKET 2>/dev/null || true
unset EGR_SOCKET

vram_mb() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | head -1; }
# VRAM attributable to a pid via drm fdinfo (gtt+vram), MB.
pid_vram_mb() {
  local pid=$1 total=0
  for fd in /proc/$pid/fd/*; do
    readlink "$fd" 2>/dev/null | grep -q 'dri/' || continue
    local m
    m=$(grep -E 'drm-memory-(vram|gtt)' /proc/$pid/fdinfo/$(basename "$fd") 2>/dev/null \
        | awk '{s+=$2} END{print s+0}')
    total=$((total + m))
  done
  echo $((total / 1024))
}

kill_daemons() {
  for p in $(pgrep -f 'egr serve'); do
    e=$(readlink /proc/$p/exe 2>/dev/null)
    case "$e" in */egr) kill -9 "$p" 2>/dev/null;; esac
  done
  sleep 2
  rm -f "$SOCK"
}

measure_arm() {
  local label=$1 rt=$2 dev=$3
  kill_daemons
  local v0; v0=$(vram_mb)
  echo "===== $label (infer-runtime=$rt, device=${dev:-default}) ====="
  # Start the daemon explicitly so its env is unambiguous.
  if [ -n "$dev" ]; then export EGR_BURN_DEVICE=$dev; else unset EGR_BURN_DEVICE; fi
  timeout 120 "$VK" serve --detach --idle 900 --infer-runtime "$rt" >/dev/null 2>&1
  sleep 2
  # The detach shim exits; the WORKER is the one holding the socket and it is
  # the one with >2 threads (4+ cubecl/ort pools). Pid of the listening process
  # via ss, then confirm it is an egr binary — never measure the shim.
  local dp; dp=$(ss -xlpnH 2>/dev/null | grep "$SOCK" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  if [ -z "$dp" ]; then dp=$(pgrep -f "egr serve --socket $SOCK" | head -1); fi
  echo "daemon pid=$dp env: $(tr '\0' '\n' < /proc/$dp/environ | grep -E 'EGR_INFER_RUNTIME|EGR_BURN_DEVICE' | tr '\n' ' ')"
  # Warm-up (first call pays shader/autotune compiler cost).
  /usr/bin/time -f "warmup_wall=%e" timeout 300 "$VK" quick "$Q" "$CORPUS" \
      --judge hs1 --infer-runtime "$rt" --k $K >/tmp/opencode/.w.out 2>/tmp/opencode/.w.err
  tail -1 /tmp/opencode/.w.err
  # Measured: 3 runs, take the lines.
  for i in 1 2 3; do
    timeout 300 "$VK" quick "$Q" "$CORPUS" --judge hs1 --infer-runtime "$rt" --k $K \
        2>&1 >/dev/null | grep '^timings' \
        | sed "s/.*rerank=\([0-9]*\).*judge_load=\([0-9]*\).*total=\([0-9]*\).*/run$i rerank=\1 judge_load=\2 total=\3/"
  done
  # RSS/VmHWM and VRAM after the measured runs.
  echo "RSS=$(awk '/VmRSS/{print int($2/1024)}' /proc/$dp/status)MB VmHWM=$(awk '/VmHWM/{print int($2/1024)}' /proc/$dp/status)MB pid_vram=$(pid_vram_mb $dp)MB card_total=$(vram_mb)MB (idle $v0)"
  # Scores for the ranking comparison.
  timeout 300 "$VK" quick "$Q" "$CORPUS" --judge hs1 --infer-runtime "$rt" --k $K \
      --json > /tmp/opencode/.ranks-$rt.json 2>/dev/null
  echo "hits: $(python3 -c "import json;d=json.load(open('/tmp/opencode/.ranks-$rt.json'));print(len(d.get('hits',[])))" 2>/dev/null)"
}

measure_arm ORT ort ""
measure_arm BURN-VULKAN burn vulkan
kill_daemons
echo "===== ranking comparison ====="
python3 - <<'PY'
import json
def paths(rt):
    try:
        d=json.load(open(f'/tmp/opencode/.ranks-{rt}.json'))
    except Exception as e:
        return None, f"read error: {e}"
    return [f"{h.get('path')}:{h.get('start_line')}-{h.get('end_line')}" for h in d.get('hits',[])], None
o,eo=paths('ort'); b,eb=paths('burn')
if eo or eb:
    print("NO COMPARE", eo, eb)
else:
    print("ORT  hits:", o)
    print("BURN hits:", b)
    print("IDENTICAL ORDER:", o==b, f"({len(o)} vs {len(b)})")
PY
