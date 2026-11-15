#!/usr/bin/env bash
# quick-sweep.sh — drive `egr quick --json` over probe/queries.tsv at each knob
# setting and print top-1/top-3/MRR/latency per setting. Same spine as probe/run.sh.
#
# Usage: bench/quick-sweep.sh [EGR_BINARY]   (default: target/release/egr)
# Reads: probe/queries.tsv  (query, category, expected_path, note)
# Knobs swept: --rerank-slice-words 110(default) 250 500 0(full)
#              x --static-depth default(25) / 50
# Per run: timeout 300, stderr kept in results/errors.log (never /dev/null —
# a swallowed stderr is how a panic reads as silence).
set -uo pipefail   # NO -e: one failed query must not kill the sweep
cd "$(dirname "$0")/../.."

HERE="bench/quick-sweep"
EGR="${1:-target/release/egr}"
Q="probe/queries.tsv"
CORPUS="probe/"
OUT="$HERE/results"
LOG="$OUT/errors.log"
mkdir -p "$OUT"
: > "$LOG"

# sanity: verify the query column is a real question BEFORE launching anything
# (the 2026-11-15 buggy launches read the wrong column and ran
#  `egr quick "semantic"` 50x per file; a 1-line guard up front prevents a
#  full-sweep repeat — "it terminated" is not "it worked").
q1=$(awk -F'\t' 'NR==1{print $3}' "$Q")
echo "sanity: first query = \"$q1\""
if [ "$q1" = "semantic" ] || [ "$q1" = "lexical" ]; then
  echo "BAD COLUMN (query column reads stratum?) - aborting"; exit 1
fi

SETTINGS=(
  "slice110|"
  "slice250|--rerank-slice-words 250"
  "slice500|--rerank-slice-words 500"
  "slice-full|--rerank-slice-words 0"
  "slice110-depth50|--static-depth 50"
  "slice250-depth50|--rerank-slice-words 250 --static-depth 50"
)

for setting in "${SETTINGS[@]}"; do
  label="${setting%%|*}"; flags="${setting#*|}"
  result="$OUT/$label.jsonl"
  : > "$result"
  echo "== $label ${flags:-(defaults)}"
  while IFS=$'\t' read -r stratum category query expected note; do
    [ -z "${query:-}" ] && continue
    timeout 300 "$EGR" quick "$query" "$CORPUS" --json $flags \
      > "$OUT/_one.json" 2>>"$LOG"
    rc=$?
    if [ $rc -ne 0 ]; then
      echo "  FAIL rc=$rc: $query" | tee -a "$LOG"
      continue
    fi
    python3 "$HERE/parse_one.py" "$query" "$expected" "$result" \
      < "$OUT/_one.json" 2>>"$LOG" \
      || echo "  PARSE FAIL: $query" | tee -a "$LOG"
  done < "$Q"
done
rm -f "$OUT/_one.json"

python3 "$HERE/summarize.py" "$OUT"
