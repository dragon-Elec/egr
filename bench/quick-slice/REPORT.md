# `quick`'s rerank slice: does the 110-word cut actually cost the judge its answer?

**Verdict: NO — the gate FAILS on its primary criterion. Stage 2 was not
implemented.** Whole-chunk judging recovers **0 of 3** recall losses, leaves
`found@10` unchanged at 45/50, and costs latency. The diagnosis in the brief
(slicing amputates the answer) was correct about the *mechanism* and wrong
about its *magnitude*: the truncated answer does not change hs1's verdict,
because hs1 ranks that chunk low for a reason slicing cannot fix.

Measured at commit `fc8b248` (HEAD), binary built from it with
`CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/media/ray/data/scratch/egr-slice-target`,
`env -u ORT_DYLIB_PATH` throughout, zero warnings.

Harness: `arm.py` — one real `egr quick --json` subprocess per query, 50
queries from `probe/queries.tsv`, `|`-alternatives honoured, `/usr/bin/time -f
"%M %e"` for peak RSS, per-run exit codes checked, no `set -e`, stderr kept in
`arm*.err`, and a printed DRY-RUN record before each 50-query loop.

## Pre-registered criteria (written before the runs)

| # | criterion | result | verdict |
|---|---|---|---|
| 1 | whole-chunk hs1 recovers ≥2 of the 3 recall losses (idx 9, 17, 40) | **0 of 3** | **FAIL** |
| 2 | whole-chunk hs1 loses ≤1 top-1 vs v2's 36/50 | 37/50 (**+1**) | PASS |
| 3 | median total latency < 2.5 s | **2023 ms** | PASS |
| 4 | nothing truncated at hs1's 8192 ceiling | verified (below) | PASS |

Criterion 1 fails, so per the brief: STOP. No default change, no Stage 2.

## Quality

| arm | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|
| hs1, 110 words (v2, committed) | 36/50 | 40/50 | 45/50 | 0.7770 |
| **hs1, whole chunk** | **37/50** | **41/50** | **45/50** | **0.7898** |
| f2llm, 110 words, warm daemon | 30/50 | 38/50 | 48/50 | 0.7134 |
| f2llm, whole chunk, warm daemon | 31/50 | 39/50 | 47/50 | 0.7099 |

Whole-chunk hs1 is **slightly better at ordering** (+1 top1, +1 top3, MRR
+0.013) and **exactly the same at recall**. It does not fix what it was
intended to fix.

### The three recall losses, individually

All three were located by the brief as hs1 rank-0 / f2llm-found. Re-measured
at `--k 200 --per-file 0`, i.e. the whole 25-chunk union, so selection cannot
hide them:

| idx | document | hs1 @110 | hs1 @whole | f2llm | at k=200, whole |
|---|---|---:|---:|---:|---:|
| 9 | `deploy.sh` | 0 | 0 | 7 | **rank 19** |
| 17 | `bundle.min.js` | 0 | 0 | 9 | **rank 13** |
| 40 | `dmesg.log` | 0 | 0 | 4 | **rank 13** |

**These are RANKING failures, not selection and not amputation.** The
documents are in the union the whole time; hs1 puts them at 13–19 of 25. Whole
chunk moves them by one place (20→19, 14→13, 15→13). A judge that ranks a
document 19th of 25 with its full text in hand is expressing a judgment, not
suffering a cut.

### The mechanism, verified — and it is real but not decisive

`logs/dmesg.log` is 3349 B and chunks into two pieces. The answering chunk is
**167 words** (`usb 2-3: USB disconnect`, line 48, at **word 112**), so the
110-word slice genuinely drops it:

```
chunk2 words=167  answer present=True
slice110 words=110  answer in slice? False   <- the cut really does remove it
```

The slice flag demonstrably reaches the judge — the same chunk scores
**−9.5978 at 110 words and −9.6941 whole**, i.e. the input changed. And the
verdict got *worse*: with the answer visible, hs1 scored the chunk **lower**.
Both dmesg chunks land at 13 and 17; the answer-less one still outranks the
one that answers the query. The 110-word cut was never the reason.

This is the honest version of the "smoking gun": the amputation is real, and
it is not what costs the recall.

## The latency question the brief asked, answered

Median `score_ms` (the judge/embed work alone, per query):

| arm | median | p90 | max |
|---|---:|---:|---:|
| hs1, 110 words | 800 ms | 1056 | 1743 |
| **hs1, whole chunk** | **1028 ms** | 1362 | 1573 |
| f2llm, 110 words (daemon) | 1404 ms | 1972 | 2667 |
| **f2llm, whole chunk (daemon)** | **1791 ms** | 2229 | **2951** |

**Whole-chunk f2llm is affordable but pointless: +387 ms median (+28%) for
+1 top1 and −1 found@10.** The old 2154 ms/28-on-660-char figure is in the
same family as the 1791 ms measured here. It is not a catastrophe, and it
buys nothing, so it should not become the default.

Total `quick` medians: hs1@110 1742 ms, hs1@whole 2023 ms, f2llm@110 daemon
1496 ms, f2llm@whole daemon 1883 ms. Peak RSS: hs1 582 MB, f2llm per-invocation
188 MB with a **673 MB daemon resident** after the 50-query arm.

## Truncation: nothing cuts at the shipped ceiling

`quick`'s JSON has no `truncated` field, so "exit 0" is the only available
proof — and that proof is only worth anything if the refusal is armed. It is:

```
EGR_MAX_TOKENS=64, 2000-char CJK chunk, --rerank-slice-words 0
  hs1      exit 1  "refusing to embed the query or a rerank slice: 1 text ...
                    exceeds the 64-token limit (the worst needs 956 tokens)"
  embedder exit 1  "refusing to embed the query or a rerank slice: 1 text ...
                    exceeds the 64-token limit (the worst needs 1146 tokens)"
```

`EGR_ALLOW_TRUNCATION` is unset, so exit 0 at the default ceiling means no
pair was cut. Confirmed for both judges on the worst input available
(2000 chars of dense CJK, 1146 tokens for f2llm, 956 for hs1 — both far under
their 2048/8192 ceilings).

## What this means for the shipped default

The 110-word slice should stay. It is **231 ms faster** (median total) than
whole-chunking and costs **one** top-1. Nothing measured here justifies making
the judge carry 2–4× more tokens per candidate.

There IS a real, separate finding, and it is not this lane's: hs1's recall
deficit against f2llm (45 vs 48 found@10) is a **ranking** deficit on documents
it has in hand. Any future attempt to close it has to be about the judge's
scoring of long log-ish chunks, not about what text it receives.

## Residual, named

idx 9 (`deploy.sh`) is a **25-word whole file** whose entire text fits inside
the 110-word slice with room to spare. hs1 ranks it 19th of 25. That is a
genuine model judgment — the file is short, nothing is truncated, and hs1
simply prefers other chunks. It is the cleanest evidence that the recall gap
is not a slicing artefact, and it should be quoted as such.

## Files

- `arm1_hs1_whole.tsv` — hs1, `--rerank-slice-words 0`, in-process
- `arm2_f2llm_whole.tsv` — f2llm, `--rerank-slice-words 0`, warm daemon
- `arm3_f2llm_110_daemon.tsv` — f2llm, 110 words, warm daemon (the fair
  same-daemon comparison the earlier nodaemon arms could not give)
- `arm1.err` / `arm2.err` / `arm3.err` — per-query stderr, including the dry-run
  record and `/usr/bin/time` RSS lines
- `arm.py`, `score.py` — harness and analysis
- the 110-word hs1 arm is reused from
  `bench/hs-rerank-1/judge-integration/hs1-v2.tsv` (same binary lineage, same
  corpus, same harness shape) and was NOT re-run or edited.
