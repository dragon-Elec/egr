# `quick`'s rerank slice: does the 110-word cut actually cost the judge its answer?

**Verdict: NO. The pre-registered gate FAILS on its primary criterion (0 of 3
recoveries). Stage 2 was not implemented; no source change was made. This null
is the deliverable.**

Measured at commit `fc8b248` (HEAD), binary built from it with
`CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
CARGO_TARGET_DIR=/media/ray/data/scratch/egr-slice-target`,
`env -u ORT_DYLIB_PATH` throughout, zero warnings.

Harness: `arm.py` — one real `egr quick --json` subprocess per query, 50
queries from `probe/queries.tsv`, `|`-alternatives honoured, `/usr/bin/time -f
"%M %e"` for peak RSS (VmHWM), per-run exit codes checked, no `set -e`, stderr
kept per arm in `arm*.err`, and a printed DRY-RUN record before each 50-query
loop.

## Pre-registered criteria (written before the runs)

| # | criterion | result | verdict |
|---|---|---|---|
| 1 | whole-chunk hs1 recovers **≥2 of 3** recall losses (idx 9, 17, 40) | **0 of 3** | **FAIL** |
| 2 | whole-chunk hs1 loses **≤1** top-1 vs v2's 36/50 | 37/50 (**+1**) | PASS |
| 3 | median total latency **< 2.5 s** | 2023 ms | PASS |
| 4 | nothing truncated at hs1's 8192 ceiling | exit-0 + armed-gate proof (below) | PASS |

Criterion 1 fails → per the brief: **STOP**. No default change, no Stage 2.

## Quality

| arm | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|
| hs1, 110 words (`hs1-v2.tsv`, reused, not re-run) | 36/50 | 40/50 | 45/50 | 0.7770 |
| **hs1, whole chunk** | **37/50** | **41/50** | **45/50** | **0.7898** |
| f2llm, 110 words, warm daemon | 30/50 | 38/50 | 48/50 | 0.7134 |
| f2llm, whole chunk, warm daemon | 31/50 | 39/50 | 47/50 | 0.7099 |

Whole-chunk hs1 orders **slightly** better (+1 top1, +1 top3, MRR +0.013) and
is **exactly unchanged at recall**. It does not fix what it was meant to fix.

### The gate, row by row

| idx | document | hs1 @110 | hs1 @whole | f2llm @110 | f2llm @whole |
|---|---|---:|---:|---:|---:|
| 9 | `deploy.sh` | 0 | **0** | 7 | **0** |
| 17 | `bundle.min.js` | 0 | **0** | 9 | **7** |
| 40 | `dmesg.log` | 0 | **0** | 4 | **5** |

hs1 recovered none. Notably f2llm-whole recovered idx 17 and idx 40 but **lost
idx 9**, which it had found when sliced — so whole-chunking is not even a net
recall gain for the embedder (48 → 47 found@10).

## Diagnosis: the slicing hypothesis is dead for all three

Run at `--k 50 --per-file 0 --judge hs1 --rerank-slice-words 0`, i.e. the whole
25-chunk union with the full chunk text handed to hs1. No truncation, nothing
amputated:

| idx | expected doc | rank in union | score | rank-1 doc | its score | gap |
|---|---|---:|---:|---|---:|---:|
| 9 | `deploy.sh` | **19 / 25** | −9.3286 | `login_page.ts` | −4.7333 | −4.595 |
| 17 | `bundle.min.js` | **13 / 25** | −7.6437 | `html_escape.rs` | −2.3109 | −5.333 |
| 40 | `dmesg.log` | **13 / 25** | −9.5431 | `runbook.md` | −7.2974 | −2.246 |

**These are RANKING failures, and the documents are in the union the whole
time.** hs1 prefers other text by 2.2–5.3 logits — not a near-miss that more
context would tip.

### idx 40 in detail — hs1 does not lose its answer, it disputes it

`logs/dmesg.log` is 3349 B and chunks into two pieces. The answering chunk is
**167 words**, and `usb 2-3: USB disconnect` (line 48) sits at **word 112**, so
`slice_words(body, 110)` genuinely drops it:

```
chunk2 words=167  answer present=True
slice110 words=110  answer in slice? False      <- the cut is real
```

The flag demonstrably reaches the judge (the same chunk scores **−9.5978**
sliced and **−9.6941** whole). And with the answer visible, hs1 scores that
chunk **lower**, and still below the answer-less chunk beside it:

| rank | lines | contains `USB disconnect` | score |
|---:|---|---|---:|
| 13 | 1–26 | **False** | **−9.5431** |
| 17 | 27–49 | **True** | −9.6941 |

hs1 ranks the chunk that does not answer the query **above** the one that
does. Slicing was never wearing the judge's costume here.

### idx 9 — the class proof

`deploy.sh` is a **25-word whole file**: its entire text fits inside a 110-word
slice with room to spare, so no slicing exists to blame. hs1 ranks it **19th of
25** at −9.3286 against a rank-1 of −4.7333. That is a genuine model judgment,
and it establishes that "hs1 buries short documents it has in full" is a
pre-existing behaviour class — idx 17 and 40 belong to it, not to the slice.

**Conclusion:** the brief's diagnosis was right about the mechanism (the cut is
real, and it removes the dmesg answer) and wrong about the consequence (the
answer's presence does not change hs1's opinion). hs1's recall deficit against
f2llm is a **ranking** deficit on long, log-like chunks with their full text in
hand.

## Latency — the numbers the brief asked for

Median `score_ms` = the judge/embed work alone, per query:

| arm | median | p90 | max |
|---|---:|---:|---:|
| hs1, 110 words | 800 ms | 1056 | 1743 |
| **hs1, whole chunk** | **1028 ms** | 1362 | 1573 |
| f2llm, 110 words (warm daemon) | 1404 ms | 1972 | 2667 |
| **f2llm, whole chunk (warm daemon)** | **1791 ms** | 2229 | **2951** |

- **hs1 whole-chunk costs +227 ms median of scoring (+28.4%)** — 1028 vs 800.
  (Total-minus-load agrees: ~1168 vs ~922 ms, the difference being the
  unchanged walk/static/fts stages.) It buys +1 top1 and no recall.
- **f2llm whole-chunk costs +387 ms median (+27.6%)** — 1791 vs 1404, p90 +257
  and max +284. **Affordable for the embedder too** (nothing approaches the
  2.5 s gate on its own), but it buys **+1 top1 and −1 found@10**, so there is
  no case for making it the default either.
- The old 2154 ms/28-on-660-char measurement sits in the same family as the
  1791 ms here. The 110-word slice was never protecting against a catastrophe;
  it is simply cheaper and (for f2llm) one document better at recall.

Total `quick` medians: hs1@110 1742, hs1@whole 2023, f2llm@110-daemon 1496,
f2llm@whole-daemon 1883 ms. Peak RSS: hs1 582 MB transient; f2llm 188 MB
per-invocation plus a **673 MB daemon** left resident after the 50-query arm.

## Truncation — verified, with the artifact caveat stated

`quick`'s JSON has **no `truncated` field** (the embedder arms have one;
`quick` does not), so the harness's `truncated` column could only ever be
empty — a harness defect, now fixed to record `exit0`/`rc<N>` and to strip
`EGR_ALLOW_TRUNCATION` explicitly. **The committed TSVs predate that fix and
therefore carry an empty column.** The criterion rests on two things that do
hold:

1. `EGR_ALLOW_TRUNCATION` unset → an over-long pair is a hard refusal, so
   exit 0 means nothing was cut. All 150 runs exited 0.
2. The refusal is **armed and proven**, on the worst input available (2000
   chars of dense CJK, `--rerank-slice-words 0`):

```
EGR_MAX_TOKENS=64
  hs1      exit 1  "refusing to embed the query or a rerank slice: 1 text ...
                    exceeds the 64-token limit (the worst needs 956 tokens)"
  embedder exit 1  "refusing to embed the query or a rerank slice: 1 text ...
                    exceeds the 64-token limit (the worst needs 1146 tokens)"
```

956 tokens for hs1 (ceiling 8192) and 1146 for f2llm (ceiling 2048) are both
comfortably inside their ceilings at the shipped defaults.

## What this means for the shipped default

**The 110-word slice stays.** It is 228–281 ms cheaper per `quick` call (scoring / total) and
costs one top-1; nothing measured here justifies tripling the judge's tokens
per candidate. There is no Stage-2 change to make.

## Residual, named

- **idx 9 `deploy.sh`** — a 25-word whole file hs1 ranks 19/25. Nothing is
  truncated; this is model judgment. Do not attribute it to slicing.
- **The real open question** for anyone who wants hs1's recall back: why does a
  cross-encoder score a 167-word syslog chunk at −9.7 when the query is
  answered inside it by an explicit `USB disconnect` line? Candidates worth
  measuring later (not this lane): the chunk's preceding 111 words of unrelated
  kernel boot trace may dominate the CLS judgment; a per-chunk window scan
  (score N windows, keep the best) is the obvious experiment, and it is a
  *windowed scoring* change, not an *input amputation* change.
- **harness defect, fixed after the fact**: the `truncated` column was
  unpopulated, and `EGR_ALLOW_TRUNCATION` could in principle have been
  inherited. Both fixed in `bench/quick-slice/arm.py`; the raw TSVs in this
  directory predate the fix, and the column is empty in all three.

## Files

- `arm1_hs1_whole.tsv` — hs1, `--rerank-slice-words 0`, in-process
- `arm2_f2llm_whole.tsv` — f2llm, `--rerank-slice-words 0`, warm daemon
- `arm3_f2llm_110_daemon.tsv` — f2llm, 110 words, warm daemon (the fair
  same-daemon comparison the earlier daemon-less arms could not give)
- `arm1.err` / `arm2.err` / `arm3.err` — per-query stderr: the dry-run record
  and `/usr/bin/time` RSS lines
- `arm.py`, `score.py` — harness and analysis
- the hs1@110 arm is reused from
  `bench/hs-rerank-1/judge-integration/hs1-v2.tsv` (same binary lineage, same
  corpus, same harness shape). Not re-run; not edited.
