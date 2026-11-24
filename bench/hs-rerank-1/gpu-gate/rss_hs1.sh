#!/bin/bash
# Daemon RSS after a warm hs1 seat, one arm per run, read from the process that
# actually HOLDS the socket (verified by fd), not the detach shim.
set -u
VK=/media/ray/data/scratch/egr-target/release/egr
SOCK=/run/user/1000/egr/daemon.sock
Q="where are chunk boundaries decided"

reap() {
  for p in $(pgrep -f 'egr serve'); do
    e=$(readlink /proc/$p/exe 2>/dev/null)
    case "$e" in */egr) kill -9 "$p" 2>/dev/null;; esac
  done
  sleep 2
  rm -f "$SOCK"
}

# The listener pid: the process whose fd table holds the bound socket.
listener() { ss -xlpnH 2>/dev/null | grep "$SOCK" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }

run_arm() {
  local label=$1 rt=$2 dev=$3
  reap
  if [ -n "$dev" ]; then export EGR_BURN_DEVICE=$dev; else unset EGR_BURN_DEVICE; fi
  echo "===== $label ====="
  timeout 120 "$VK" serve --detach --idle 900 --infer-runtime "$rt" >/dev/null 2>&1
  sleep 2
  local pid; pid=$(listener)
  [ -z "$pid" ] && { echo "NO LISTENER"; return; }
  echo "listener pid=$pid exe=$(readlink /proc/$pid/exe)"
  # warm: two runs; the second is the one we measure (first pays autotune)
  timeout 400 "$VK" quick "$Q" probe/corpus --judge hs1 --infer-runtime "$rt" --k 8 >/dev/null 2>&1
  timeout 400 "$VK" quick "$Q" probe/corpus --judge hs1 --infer-runtime "$rt" --k 8 >/dev/null 2>&1
  echo "RSS=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status)MB VmHWM=$(awk '/VmHWM/{print int($2/1024)}' /proc/$pid/status)MB threads=$(awk '/Threads/{print $2}' /proc/$pid/status)"
  local v=0
  for fd in /proc/$pid/fd/*; do
    readlink "$fd" 2>/dev/null | grep -q 'dri/' || continue
    local m; m=$(grep -E 'drm-memory-(vram|gtt)' /proc/$pid/fdinfo/$(basename "$fd") 2>/dev/null | awk '{s+=$2} END{print s+0}')
    v=$((v+m))
  done
  echo "VRAM(daemon)=$((v/1024))MB"
}
run_arm "ORT" ort ""
run_arm "BURN-VULKAN" burn vulkan
reap
