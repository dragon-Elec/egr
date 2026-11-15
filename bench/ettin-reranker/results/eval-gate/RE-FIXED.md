# eval-gate RE-RUN with the fixed ettin score head — 2026-11-15

Supersedes the ettin-17m columns of `REPORT.md`. Trigger: commit 8daab91 fixed
`rerank_run.py`'s numpy head, which had bound GELU to the Dense **input**
(`gelu(x) @ d2.T`, equal-precedence left-assoc) instead of linear-then-GELU
(`gelu(x @ d2.T)`), the sentence-transformers `Dense` architecture and the fused
ONNX graph. Every past ettin-17m gate number used the buggy head. This re-runs
the ettin side and compares against the committed f2llm ranks (f2llm's own path
never used the numpy head, so its committed ranks are still valid).

Runtime: ONNX Runtime 1.27 CPU, Python 3.12, intra=6/inter=1, one model per
process, `env -u ORT_DYLIB_PATH`, attention-budget sub-batching
(rows×max_len² ≤ 1e6). Candidate text and pool shapes are IDENTICAL to the old
run (committed `probe_pools.json` / `probe_chunks.json`; `bench/data/pools_*.json`
+ `subset_*.json` for cosqa/csn-python — verified byte-order-identical query and
rel_slot vs the committed ranks: 0 mismatches).

## Correctness of the fixed path — two independent checks

1. **Fused-ONNX cross-check.** The fixed numpy head vs the fused graph
   (FUSED-EXPORT.md reference, both post-fix) on 12 cosqa pairs:
   **max abs diff 1.9e-6** (PASS < 1e-4). The re-run uses the architectural head.
2. **Harness replay.** Re-running the probe stratum with the PRE-fix head
   (`git 8daab91^`) reproduces the committed `ranks_e17_probe.json` **exactly:
   0/50 rank mismatches**. So every probe delta below is attributable to the
   head fix, not to the reconstruction of the harness or pools.

## Delta table

Pool A = 1 relevant + 27 random distractors (660-char slices). Probe = 50
queries.tsv through the real quick candidate pipeline (110-word slices), 48 with
the expected chunk in the union. Metrics are top1/top3/rec@10/MRR.

### Cosqa (Pool A, the decision stratum)

| model | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |
|---|---|---|---|---|---|
| f2llm-80m | 0.867 | 0.947 | 0.960 | 0.910 | [0.915, 0.982] |
| ettin-17m **old (buggy)** | 0.840 | 0.940 | 0.967 | 0.894 | [0.924, 0.986] |
| ettin-17m **fixed** | **0.853** | 0.940 | **0.967** | **0.902** | [0.924, 0.986] |

### CodeSearchNet-python (Pool A)

| model | top1 | top3 | rec@10 | MRR |
|---|---|---|---|---|
| f2llm-80m | 0.987 | 0.993 | 0.993 | 0.990 |
| ettin-17m **old (buggy)** | 0.993 | 0.993 | 0.993 | 0.994 |
| ettin-17m **fixed** | 0.993 | 0.993 | 0.993 | 0.994 |

### Probe stratum (48/50, real quick pipeline)

| model | top1 | top3 | rec@10 | MRR | fixes f2llm | breaks vs f2llm |
|---|---|---|---|---|---|---|
| f2llm-80m | 31/48 | 39/48 | 0.979 | 0.751 | — | — |
| ettin-17m **old (buggy)** | 32/48 | 37/48 | 0.938 | 0.739 | 2 | 4 |
| ettin-17m **fixed** | 31/48 | **34/48** | **0.917** | 0.708 | 2 | **7** |

## Head-to-head fixes/breaks (Pool A vs f2llm)

| dataset | old: fix / break | fixed: fix / break |
|---|---|---|
| cosqa | 1 / 2 | **0 / 1** |
| csn-python | 0 / 0 | 0 / 0 |

The fixed head removes one break on cosqa and adds no fix — a net −1 loss for
ettin vs f2llm, i.e. strictly fewer disagreements, all in ettin's favour set.

## The rank-2 cohort (12 cosqa queries where buggy ettin sat at rank 2)

This is the near-tie band the bug was expected to reorder. Outcome: **11 of 12
stayed at rank 2, 1 improved to rank 1 (idx 91, "python get function keyword
names"), 0 worsened.** The buggy head's rank-2 calls were already correct on
this cohort; the fix did not churn it. (The overall cosqa fix produced 11 rank
changes across all 150 queries, concentrated in ranks 3-26, not the near-tie
band — top1 +2 / −0, top3 +1 / −1, rec@10 unchanged at 145/150.)

## Verdict

**The pre-registered dataset gate PASSES, and the fix slightly improves it; the
probe-stratum parity claim does NOT survive.**

- **Dataset strata (the gate criterion): PASS, slightly strengthened.** rec@10
  is unchanged on both datasets (cosqa 0.967, csn 0.993) and remains ≥ f2llm on
  both. Cosqa **top1 rose 0.840 → 0.853** and **MRR 0.894 → 0.902** with the
  corrected head — ettin narrowed the top1 gap to f2llm (0.867) from 2.7 to
  1.4 pts. The rank-2 cohort was not disturbed.
- **Probe stratum: the old "no regression" claim is retracted.** With the true
  head, ettin-17m on 48 real-pipeline queries is 31/48 top1 (was 32/48), 34/48
  top3 (was 37/48), rec@10 0.917 (was 0.938), and its breaks vs f2llm rise from
  4 to 7. The corrected head is *worse* on the real quick candidates than the
  buggy one was reported to be. Three top3 losses, zero gains; the per-query
  moves (idx 4 "raw octets" 2→6, idx 44 "background dump" 3→10, idx 13 "processor
  load" 1→2) are all demotions.

**Does the judge-seat decision change?** The dataset-gate PASS stands and is if
anything cleaner (correct architecture, top1/MRR up, fewer breaks). But the
probe stratum — the only stratum that runs the actual `egr quick` candidate
pipeline — moved from "marginally better top1, marginally worse top3" to
"top3 and rec@10 clearly behind f2llm (34 vs 39, 0.917 vs 0.979)". At n=48 with
Wilson CIs that overlap heavily this is still within noise on its own, but the
direction is now unambiguously *negative* on the deployment-shaped stratum, so
the old REPORT's claim that ettin shows "no regression there either" must be
retracted. The decision should be re-framed: ettin-17m is parity-to-better on
the pooled dataset gate (rec@10) and 3.7× faster, but it is no longer defensible
to claim probe-stratum parity — treat the probe stratum as mildly favouring
f2llm's ordering quality on short (110-word) slices while the fixed head is
cleaner at the pooled/660-char shape.

## Deviations & reproduction

- `/tmp/opencode/ettin-probe/` (pools, subsets, model copies) was wiped before
  this run. Pools/subsets were recovered from the committed staging
  `bench/data/pools_*.json` + `subset_*.json` (Nov 14 00:54, two minutes before
  the committed ranks) — verified identical query/rel_slot order vs
  `ranks_e17_*.json` (0 mismatches). No parquet regeneration or CoIR re-fetch
  was needed.
- Model weights are the in-repo originals (sha-checked:
  `models/ettin-17m/model.onnx` = 2a375cce…, matches `sha256.txt`); the probe
  symlinks point at them.
- Fixed-head ranks: `ranks_e17_{cosqa,csn_py}_fixed.json` (dataset strata, exact
  `rerank_run.py` code path), `ranks_e17_probe_fixed.json` (committed pools).
  Metrics: `metrics_fixed.json`. Scripts: `rerank_run.py` (unchanged, fixed
  head), `probe_rerank.py`, `metrics_fixed.py`, `crosscheck_fused_head.py`,
  `validate_probe_oldhead.py`, `diff_queries.py`.
- Commands (all `env -u ORT_DYLIB_PATH /tmp/opencode/export-probe/bin/python`,
  timeout-armed, stderr kept):
  `rerank_run.py --model e17 --datasets cosqa` (29 s) then `--datasets csn_py`
  (69 s); `probe_rerank.py --model e17 --out …/ranks_e17_probe_fixed.json`;
  `crosscheck_fused_head.py --fused /tmp/opencode/ettin-17m-fused.onnx
  --pairs 12`; `validate_probe_oldhead.py`; `metrics_fixed.py`.
- ORT 1.27 (probe) vs 1.31 (egr); n=150/dataset under-powered for the ±2-pt
  band (Wilson CIs overlap) — same caveat as the original REPORT.
