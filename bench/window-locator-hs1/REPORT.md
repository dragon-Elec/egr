# Static-window → hs1: the open matrix cell, measured (2026-11-19)

**VERDICT: the gate does NOT clear — 1 of 3 recoveries against a required 2 —
so the shipped top-slice stays. BUT this is NOT a null: static windowing
recovers the query everyone cared about, and the ORACLE shows a real ceiling
that a better picker could reach.**

Concretely:
- `idx 40` ("which peripheral kept dropping and coming back") goes from
  **rank 15 → rank 5** at 220 words and **15 → 9** at 110 words. The static
  window locator finds the answer that two previous hs1 sweeps missed.
- The **oracle** (hs1 scores every window, best wins) recovers the same
  document and adds **+1 found@10 and +1 top1** over the shipped arm:
  `46/48 found@10, 37/48 top1` vs `45/48, 36/48`.
- `idx 9` and `idx 17` do **not** move in any arm, for a reason that has
  nothing to do with windowing (below).

## Provenance

| | |
|---|---|
| harness (new) | `judge_hs1.py`, `run_hs1_arms.py`, `score_hs1_arms.py` in this dir |
| harness (reused, unchanged) | `bench/window-locator/{potion_static,metrics}.py`, `egr_chunker.py`, `pipeline.py`, `make_pools.py` |
| pools | `bench/ettin-reranker/results/eval-gate/{probe_chunks,probe_pools}.json` via `make_pools.py --pools committed` — the GATE mode, so Arm A is comparable to the committed `ranks_f2llm_probe.json` lineage. Copied here as `pools.json`. |
| hs1 artifacts | `models/hs-rerank-1/` — **identity `hs-rerank-1:fa59a8798e868226:609d8f4c067cd395`** (sha256 prefixes of `model.onnx` + `tokenizer.json`, the same two files `src/judge.rs` hashes for `model_id`) |
| hs1 runtime | Python `onnxruntime` 1.27.0, CPU, intra=6 / inter=1. **REPLICA NUMBER** — the shipped path uses ORT 1.31 through Rust. Direction and rank order are what transfer; absolute ms do not. |
| potion | numpy table path (`potion_static.py`), validated against ORT at cosine 1.000000000 in the original lane |
| git | harness at `22161b1` + this lane's new files; **no `src/` change** |
| box | i5-12400F, ~3.8-4.3 GB available, one process, one hs1 session |

**Arm A reproduces the brief's reference exactly**: `36/48 top1, 40/48 top3,
45/48 found@10, MRR 0.8133` — the same 36/40/.8133 the brief quotes for the
earlier hs1 gate. That is the reproduction gate, passed before any B arm was
trusted.

The ceremony was asserted at load: `encode("alpha beta","gamma delta") ==
[2, 12603, 18820, 1, 34959, 19817, 1]` — `<bos> A <eos> B <eos>`, bos=2
eos=1, no prefixes. The smoke test reproduced the brief's probe to 4 dp
(−8.7250 / −8.8564 / −12.2315), and raw logits are used, never a sigmoid.

## Arms and scores

Windows: **110w at offsets 0/55/110/165** (4 windows), **220w at 0/110/220**
(3 windows). Denominator is 48: idx 18 and idx 19 have no expected document in
the candidate union at all (a candidate-recall miss, which no reranking can
fix, and which `metrics.py`'s convention excludes rather than scoring as a
failure).

| arm | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|
| **A — shipped top-110 slice** | 36/48 | **40/48** | 45/48 | .8133 |
| **B110 — potion picks 1 of 4×110w** | 36/48 | **40/48** | 45/48 | .8084 |
| **B220 — potion picks 1 of 3×220w** | 36/48 | 39/48 | **46/48** | .8106 |
| C110 — ORACLE, best of 4×110w by hs1 | **37/48** | **40/48** | **46/48** | **.8273** |
| C220 — ORACLE, best of 3×220w by hs1 | 36/48 | 39/48 | **46/48** | .8092 |

### Pre-registered criteria (written before the sweep)

**PRIMARY** — found@10 must recover ≥2 of idx 9/17/40, and top1 may not fall
more than 1 below Arm A. **SECONDARY** — top3 must not fall below Arm A's.

| arm | recovered | top1 | primary | top3 | secondary | verdict |
|---|---|---|---|---|---|---|
| B110 | **1/3** (idx 40) | 36 (=A) | **FAIL** | 40 (=A) | PASS | **DOES NOT CLEAR** |
| B220 | **1/3** (idx 40) | 36 (=A) | **FAIL** | 39 (−1) | **FAIL** | **DOES NOT CLEAR** |

Neither arm clears. The shipped 110-word top-slice stays.

## The three lost queries, per arm

| idx | doc | rel words | A | B110 | B220 | C110 | C220 |
|---|---|---:|---:|---:|---:|---:|---:|
| 9 | `deploy.sh` | **25** | 20 | 20 | 20 | 20 | 20 |
| 17 | `bundle.min.js` | **57–68** | 14 | 14 | 15 | 15 | 15 |
| 40 | `dmesg.log` | **167, 262** | 15 | **9** | **5** | 7 | 6 |

### idx 40 — the answer people cared about, found

`dmesg.log` chunk 37 is 167 words and holds `usb 2-3: USB disconnect` at **word
162** — the last five words of the chunk. The shipped 110-word slice sees only
the first 110 and never reads it: that is why v2 hs1 scored this document 0 and
whole-chunk hs1 still buried it at rank 13.

Both windowed arms **recover it**:

- **220w**: chunk 37 fits entirely (167 ≤ 220), so the locator hands hs1 the
  whole chunk, and the document rises **15 → 5**.
- **110w**: the locator picks the window at **offset 110** — words 110–167 —
  which contains the answer, and the document rises **15 → 9**.

The 220w arm wins because it does not have to *choose*: at 167 words the chunk
is simply not long enough to truncate.

**The mechanism is monotone in how much of the answer the judge sees**, and the
logit tracks the rank exactly:

| arm | what hs1 receives from chunk 37 | best relevant logit | rank |
|---|---|---|---:|
| A | words 0–109 (no answer) | −8.925 | 15 |
| B110 | words 110–167 (answer at 162) | −8.168 | 9 |
| B220 | all 167 words | −7.575 | 5 |

That is not a reordering coincidence: giving hs1 the answer text raises the
document's score by 1.35 logits, and the rank follows. The 220w arm also
**demotes the wrong chunk**: chunk 36's window at offset 220 (42 words of tail
noise) replaces its head window, and the max over the relevant pair is what
rises.

### idx 9 and idx 17 — windowing cannot act, and this is structural

This corpus is **almost entirely short chunks**: median chunk is 36 words,
only **3 of 50 chunks exceed 110 words**, and only **9 of 50 queries** have a
relevant chunk longer than 110 words at all (`[40,41,42,43,45,46,47,48,49]` —
almost all of them the dmesg/syslog logs).

- `idx 9` `deploy.sh` is **25 words**. It fits inside a 110-word slice with
  85 words to spare. Every arm sends hs1 the identical text, so every arm
  ranks it 20. This is a model judgment and **nothing about windowing can
  change it** — including the oracle.
- `idx 17` `bundle.min.js` chunks are **57–68 words**, also entirely inside a
  110-word slice. Same conclusion, and B220/C220 rank it *worse* (14 → 15)
  because a wider window changes nothing while the rest of the union is
  re-scored.

So "0 of 3" from the earlier whole-chunk lane and "1 of 3" here are the same
statement: **two of the three losses were never sliceable in the first place.**

## The oracle: the real finding

C110 is not a proposal, it is the ceiling of the idea — hs1 itself picks which
window to judge. It is the only arm that beats Arm A on **both** ordering and
recall:

```
A    36/48 top1, 45/48 found@10, MRR .8133
C110 37/48 top1, 46/48 found@10, MRR .8273   (+1, +1, +0.014)
```

B110 gets the same +1 found@10 but loses it back on MRR (.8084 < .8133)
because its potion-driven pick moves the wrong candidates for other queries:
it **recovered idx 40 and lost idx 42** (net 0), where C110 recovered idx 40
and lost nothing (net +1).

**That is the actionable sentence:** windowing is worth about +1 top1 and +1
found@10 on this corpus, and the potion locator converts roughly none of it
because it picks the wrong window for other chunks. A better picker — or a
two-stage "potion proposes 2-3, hs1 arbitrates" — has headroom; a potion-only
pick does not.

Do not oversell it: +1 of 48 is inside noise on this n (Wilson 95% on
46/48 vs 45/48 overlaps almost entirely), and the corpus is 3 long chunks
out of 50. The honest claim is **"the mechanism works and the picker is the
bottleneck"**, not "windowing wins".

## Cost

| arm | hs1 pairs/query | judging ms/query (replica) |
|---|---:|---:|
| A | 25 | 689 |
| B110 | 25 | 695 |
| B220 | 25 | 716 |
| C110 | **110** | 1688 |
| C220 | **94** | 1590 |

The B arms cost **~1-4% more** than A: the locator adds 0.15 s per 50 queries
total (potion is numpy), and hs1 still judges exactly one text per candidate.
**The oracle costs ~2.4×** — it judges every window, which is why the oracle is
a ceiling and not a design.

`max_pair_tokens` was **887** across all 7 899 pairs (ceiling 8192), so nothing
truncated; hs1's `LongestFirst` pair truncation never fired. No `truncated`
evidence to report because there was none.

## Follow-up on the same pools: `REPORT_MAXSIM.md`

The picker this report blamed was later replaced with a per-token MaxSim
locator over the SAME potion table (no new model). Result: the pre-registered
gate still fails on idx 40 — because hs1 itself prefers boot filler to the
answer line there — but the picker holds idx 42 and takes top1 to the oracle's
level, and a 32-token window recovers BOTH idx 40 and idx 42 and beats the
oracle's found@10 (47 vs 46) at a cost of three top-1 hits on short chunks.
See `REPORT_MAXSIM.md`. Its reference arms are this file's `arms.json`,
loaded and never re-run.

## What to do with this

1. **Ship nothing.** The gate failed; the 110-word slice stays.
2. **Do not build a "wider window" feature.** 220w does not clear the gate and
   costs a top3 on other queries.
3. **If anyone revisits this**, the instrument is already here: `C110` proves
   the ceiling and `B110` proves the picker is the loss. The measurable next
   step is a picker better than potion-argmax (hash the window overlap, or let
   hs1 arbitrate between the top-2 potion windows at ~2× judging cost instead
   of the oracle's ~4.4×). That is a real follow-up, not this lane.

## Residuals, stated

- **REPLICA NUMBERS.** ORT 1.27 in Python vs the shipped 1.31 in Rust, and
  numpy potion vs ORT potion. Arm A's *rank order* reproduces the committed
  36/40/45/.8133 exactly, which is the property that matters; the millisecond
  figures are not the shipped path's and are labelled as such.
- **n=48 scored.** idx 18 and idx 19 are candidate-set misses. +1 differences
  here are not statistically distinguishable from noise; the sign and the
  mechanism are what carry.
- **`idx 40` at 220w is partly "no truncation at all".** The 167-word chunk
  fits in a 220-word window. That is a legitimate consequence of the width
  choice, but it means the 220w result is closer to "stop slicing" than to
  "pick a window well", and the whole-chunk sweep (`bench/quick-slice/`) found
  no gain from stopping slicing. The difference between those two runs is the
  corpus (50 chunks here vs 42 files/50 chunks there, same corpus actually) —
  and whole-chunk scoring in `bench/quick-slice` used the full 25-chunk union
  with `--per-file 0`, whereas this harness applies no per-file cap either. The
  discrepancy is unresolved and is the one thing I would check first if
  someone leans on the 220w number.

## Files

- `arms.json` — every record: per-arm ranks, relevant-candidate logits, which
  window the locator picked per relevant chunk and whether it was the whole
  chunk, plus timings and artifact identity
- `arms.err` — the per-query progress log (including the dry-run record) and
  load timings
- `score.txt` — the criteria table and per-query fate, as scored
- `pools.json` — the committed gate pools this ran against
- `judge_hs1.py`, `run_hs1_arms.py`, `score_hs1_arms.py` — the harness; the
  `judge_hs1.py` header documents every transposition from the Rust and
  self-asserts the pair template at load
