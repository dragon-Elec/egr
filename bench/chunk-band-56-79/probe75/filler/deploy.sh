#!/bin/sh
set -eu
# Restart one worker at a time and wait for readiness between steps, so a bad
# release stops the roll at the first unhealthy node.
for node in $(cat nodes.txt); do
  ssh "$node" restart-worker
  ssh "$node" wait-ready
 done
