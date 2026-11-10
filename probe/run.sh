#!/usr/bin/env bash
# §10 probe harness — the milestone-2 model gate.
#
# Measures recall@10 over a fixed 40-query ground truth (probe/queries.tsv)
# on a self-contained corpus (probe/corpus/), for both backends:
#   stub  — hash vectors + BM25 (v1 behaviour; effectively lexical only)
#   gemma — real gemma-2-q8 vectors + BM25
#
# PASS bar (SPEC §10):
#   - gemma semantic recall must beat stub semantic recall by >= 15 points
#     (semantic = answer file shares NO query token, validated below)
#   - gemma lexical recall must not regress below stub lexical recall
#
# Usage: probe/run.sh [--k N]
# Env:   EGR=/path/to/egr  (default: target/release/egr)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
EGR=${EGR:-$ROOT/target/release/egr}
K=10
[ "${1:-}" = "--k" ] && K=${2:?k value required}

[ -x "$EGR" ] || { echo "missing binary: $EGR (cargo build --release)" >&2; exit 1; }
[ -f "$HERE/queries.tsv" ] || { echo "missing $HERE/queries.tsv" >&2; exit 1; }

WORK=$(mktemp -d /tmp/opencode/egr-probe.XXXXXX)
trap 'rm -rf "$WORK"' EXIT

# Ground-truth honesty gate: semantic queries must share no qualifying token
# with their answer file; lexical queries must literally contain their tokens.
python3 - "$HERE" <<'PY'
import re, sys, pathlib
here = pathlib.Path(sys.argv[1])
root = here / "corpus"
STOP = {"the","a","an","how","does","do","is","are","what","why","when","where",
        "to","of","in","on","for","and","or","it","its","this","that","with","by",
        "from","get","gets"}
bad = 0
for line in (here / "queries.tsv").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    parts = line.split("\t")
    if len(parts) == 3:
        cls, q, exp = parts
    elif len(parts) == 4:
        cls, _cat, q, exp = parts
    else:
        print(f"GROUND-TRUTH ERROR bad column count: {line!r}", file=sys.stderr)
        bad += 1
        continue
    for target_name in exp.split("|"):
        target = next(p for p in root.rglob("*") if str(p).endswith(target_name))
        text = target.read_text(errors="ignore").lower()
        if cls == "semantic":
            toks = {t for t in re.findall(r"[a-z0-9_.]+", q.lower()) if len(t) >= 3 and t not in STOP}
            overlap = sorted(t for t in toks if t in text)
            if overlap:
                bad += 1
                print(f"GROUND-TRUTH ERROR semantic {target_name}: overlap {overlap} in {q!r}", file=sys.stderr)
        else:
            missing = [t for t in q.lower().split() if t not in text]
            if missing:
                bad += 1
                print(f"GROUND-TRUTH ERROR lexical {target_name}: missing {missing} in {q!r}", file=sys.stderr)
if bad:
    sys.exit(1)
PY

# recall <backend> <mode> -> prints "sem_hit sem_tot lex_hit lex_tot"
recall() {
    local name=$1 mode=$2 dir="$WORK/$1" sem_hit=0 sem_tot=0 lex_hit=0 lex_tot=0
    cp -r "$HERE/corpus" "$dir"
    ( cd "$dir" && EGR_EMBEDDER="$mode" "$EGR" index . >/dev/null 2>&1 ) \
        || { echo "index failed for $name" >&2; exit 1; }

    while IFS=$'\t' read -r cls cat query expect rest; do
        local hits found=0 cand
        [ -z "${cat:-}" ] && continue
        # 3-column legacy rows: query landed in $cat, expect in $query
        if [ -z "${expect:-}" ] && [ -z "${rest:-}" ]; then
            expect=$query; query=$cat
        fi
        hits=$(EGR_EMBEDDER="$mode" "$EGR" search "$query" --root "$dir" --k "$K" 2>/dev/null \
               | awk '{print $3}' | sed 's/:[0-9]*$//' || true)
        # a ground-truth row may accept several equally-correct answers (`a|b`)
        for cand in ${expect//|/ }; do
            if grep -q -- "$cand" <<<"$hits"; then found=1; break; fi
        done
        if [ "$cls" = "semantic" ]; then
            sem_tot=$((sem_tot + 1)); sem_hit=$((sem_hit + found))
        else
            lex_tot=$((lex_tot + 1)); lex_hit=$((lex_hit + found))
        fi
    done < "$HERE/queries.tsv"
    echo "$sem_hit $sem_tot $lex_hit $lex_tot"
}

read -r S_HIT S_TOT L_HIT L_TOT < <(recall stub stub)
read -r G_HIT G_TOT GL_HIT GL_TOT < <(recall gemma gemma)

# Optional third backend (f2llm) — run when EGR_PROBE_F2LLM=1 or when its
# artifacts are present and the caller asks for the full table.
F_HIT=0; F_TOT=0; FL_HIT=0; FL_TOT=0; HAVE_F=0
if [ "${EGR_PROBE_F2LLM:-0}" = "1" ]; then
    HAVE_F=1
    read -r F_HIT F_TOT FL_HIT FL_TOT < <(recall f2llm f2llm)
fi

pct() { awk -v h="$1" -v t="$2" 'BEGIN { printf (t ? "%.1f" : "0.0"), (t ? 100*h/t : 0) }'; }

S_PCT=$(pct "$S_HIT" "$S_TOT"); G_PCT=$(pct "$G_HIT" "$G_TOT")
SL_PCT=$(pct "$L_HIT" "$L_TOT"); GL_PCT=$(pct "$GL_HIT" "$GL_TOT")
DELTA=$(awk -v g="$G_PCT" -v s="$S_PCT" 'BEGIN { print g - s }')

echo
printf 'corpus: %s files, k=%s\n' "$(find "$HERE/corpus" -type f | wc -l)" "$K"
printf '%-8s %-22s %-22s\n' "backend" "semantic recall@$K" "lexical recall@$K"
printf '%-8s %-22s %-22s\n' "stub" "$S_HIT/$S_TOT (${S_PCT}%)" "$L_HIT/$L_TOT (${SL_PCT}%)"
printf '%-8s %-22s %-22s\n' "gemma" "$G_HIT/$G_TOT (${G_PCT}%)" "$GL_HIT/$GL_TOT (${GL_PCT}%)"
if [ "$HAVE_F" = "1" ]; then
    F_PCT=$(pct "$F_HIT" "$F_TOT"); FL_PCT=$(pct "$FL_HIT" "$FL_TOT")
    printf '%-8s %-22s %-22s\n' "f2llm" "$F_HIT/$F_TOT (${F_PCT}%)" "$FL_HIT/$FL_TOT (${FL_PCT}%)"
fi
echo
echo "semantic delta: ${DELTA} points (bar: >= 15)"
echo "lexical delta:  $(awk -v g="$GL_PCT" -v s="$SL_PCT" 'BEGIN { printf "%+.1f", g-s }') points (bar: >= 0)"

if awk -v d="$DELTA" 'BEGIN { exit !(d >= 15) }' && awk -v g="$GL_PCT" -v s="$SL_PCT" 'BEGIN { exit !(g >= s) }'; then
    echo "RESULT: PASS"
else
    echo "RESULT: FAIL"
    exit 1
fi
