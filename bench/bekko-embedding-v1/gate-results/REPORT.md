# bekko-embedding-v1-a25m — accuracy gate on the two untouched strata (+2 references)

Lane: 2026-11-16. Working dir `/media/ray/data/maintainance/basic-RE/egr`.
Harness: bi-encoder shape (embed query once, embed each candidate once, cosine,
rank) reusing `bench/ettin-reranker/metrics_fixed.py`'s metric definitions so the
rows sit next to the committed hs1/f2llm rows. NOT the cross-encoder pair loop of
`run_hsrank.py`. All artefacts staged in `bench/bekko-embedding-v1/gate-results/`.

Model: `models/bekko-a25m/model.onnx` sha256 `d676a3d4…e2edd3` (matches
`SHA256SUMS`), tokenizer `8bd47075…ce1392`. Ceremony: mean pooling, `include_prompt:true`,
EMPTY prompts, full 384-d, truncate 2048 tok. ONE model session per process,
`env -u ORT_DYLIB_PATH`, `timeout` armed on every run, stderr to files (all empty).

## Pre-registered criterion (stated before numbers)

bekko passes toward index-seat consideration iff combined rec@10 is within **2 pts**
of f2llm's equivalent rows **and NO stratum is down >5 pts**. Otherwise f2llm keeps
the seat and bekko is measured-and-watchlisted.

## A + B — Pool-A gate strata (n=150, 1 relevant + 27 distractors)

| stratum | model | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |
|---|---|---|---|---|---|---|---|
| cosqa  | bekko            | 150 | 0.860 | 0.927 | 0.953 | 0.901 | [0.907, 0.977] |
| cosqa  | f2llm (this lane)| 150 | 0.860 | 0.947 | 0.967 | 0.907 | [0.924, 0.986] |
| cosqa  | f2llm (committed)| 150 | 0.867 | 0.947 | 0.960 | 0.910 | [0.915, 0.982] |
| probe  | bekko            |  48 | 0.625 | 0.792 | 0.979 | 0.732 | [0.891, 0.996] |
| probe  | f2llm (this lane)|  48 | 0.708 | 0.792 | 0.979 | 0.787 | [0.891, 0.996] |
| probe  | f2llm (committed)|  48 | 0.646 | 0.812 | 0.979 | 0.751 | [0.891, 0.996] |
| soqa   | bekko            | 150 | 0.927 | 0.980 | 0.980 | 0.954 | [0.943, 0.993] |
| soqa   | f2llm (this lane)| 150 | 0.927 | 0.967 | 0.987 | 0.948 | [0.953, 0.996] |

Δ rec@10 vs f2llm: **CoSQA −0.7 pt** (0.953 vs 0.960 committed), **SO-QA −0.7 pt**
(0.980 vs 0.987). Both inside 2 pts. On SO-QA bekko is *ahead* on top3 (+1.3) and
MRR (+0.6). The probe stratum (−8.3 pt top1) is retrieval-quality noise on the
committed pools and not part of the "never touched" ask — reported for completeness.

## C — CoREB v2603 T2C (python-cosine, n=1123 full)

egr does not ship bekko, so this is **python ORT cosine, not the binary**: each
corpus doc is one vector (truncated 2048 tok), ranked by cosine, scored with
`run_baseline.py`'s post-a33da42 formulas (graded nDCG@10: rel2→2.0, rel1→0.5;
dedup-capped recall@10 on rel2).

| model | n | graded ndcg@10 | rel2 recall@10 |
|---|---|---|---|
| bekko | 1123 | 0.3993 | 0.5691 |
| f2llm | 1123 | 0.4450 | 0.6614 |

Δ: **nDCG −4.6 pt, rel2 rec@10 −9.2 pt** — bekko is *down >5 pts* on this stratum.
The gap is systematic across the two non-degenerate subtypes: abbreviated
0.7635 vs f2llm 0.8572, full_description 0.7286 vs 0.8748; both models collapse
(≈0) on `algorithm_search`/`description_search`.

For reference, the committed **binary** `egr quick` baseline is graded_ndcg@10
0.2607 / rel2 rec@10 0.3206 (`bench/coreb/results/BASELINE.md`) — *lower* than both
python-cosine numbers, so the binary and python-cosine columns are not comparable;
only bekko-vs-f2llm within python-cosine is.

## Verdict

**FAIL.** Combined Pool-A rec@10 is within 2 pts, but CoREB is down 9.2 pts (> 5).
f2llm keeps the index seat; **bekko-a25m stays a measured-and-watchlisted challenger.**
This is consistent with the existing `REPORT.md` verdict (quality-verified,
runtime-wrong) and adds the missing code-retrieval stratum that had never been run:
even ignoring the quadratic-attention runtime, bekko does not beat f2llm on CoREB
and does not beat it on either Pool-A stratum.

## Self-verification (hand arithmetic from raw ranks)

- CoSQA bekko: 143/150 ranks ≤10 → rec@10 = **0.9533**; top1 129/150=0.8600,
  top3 139/150=0.9267, MRR 0.9013 — matches `metrics_gate.py` exactly.
- SO-QA bekko: top1 139/150=0.9267, top3 147/150=0.9800, rec@10 147/150=**0.9800**,
  MRR 0.9543.
- probe bekko: 48 scored (2 rel-absent), top1 30/48=0.6250, rec@10 47/48=**0.9792**.
- CoREB bekko: recomputed nDCG@10 / rel2 recall from the saved `ranked` lists =
  **0.3993 / 0.5691** — identical to the summary.

## Deviations & what was NOT measured

- **f2llm rerun ≠ committed f2llm ranks** (16/150 CoSQA, 12/50 probe ranks differ,
  |Δrank| ≤ 6): this lane embeds the whole 2618-doc union in one pass; the committed
  run embedded each 28-doc pool separately. int8 GEMM is batch-composition sensitive.
  Metric impact small (CoSQA rec@10 0.967 vs committed 0.960). The committed rows are
  the canonical reference; my rows are the apples-to-apples pair for bekko.
- **SO-QA BM25 Pool B got 0 relevant hits** (median `bm25_raw_count` 0): FTS5 found no
  matches for these prose queries in the 4k sample. Only Pool A is used for the gate,
  exactly as `metrics_hs1.py` does; Pool B is stored but not scored.
- **SO-QA is saturated** (both models rec@10 ≈0.98 on binary 1:1 pairs) — low
  discriminating power; treat as a floor check, not a separator.
- **CoSQA is contamination-flagged for f2llm** (`bench/cosqa/IMPORT.md`, CoIR training
  data) — continuity evidence, not a seat decision.
- **Not measured**: the real `egr quick` binary on CoREB (bekko is not shipped — this is
  the whole reason C is python-cosine); SO-QA at full n=1994 (sampled n=150 with seed 13,
  the same step-sampling as the other strata); CoREB c2c/c2t subtasks; Pool-B metrics;
  bekko latency/RSS at index scale (its quadratic ONNX attention is documented
  separately in `../REPORT.md`).

## Runtime / RSS (this box, one session per process)

| run | embed | per-query | peak RSS |
|---|---|---|---|
| bekko CoSQA (2618 docs) | 65 s | 6 ms | 927 MB |
| bekko SO-QA (2623 docs) | 88 s | 102 ms | 946 MB |
| bekko CoREB (1744 docs, long code) | 413 s | — | 821 MB |
| f2llm CoSQA | 56 s | 4 ms | 1257 MB |
| f2llm SO-QA | 98 s | 88 ms | 1310 MB |

## Artifacts

- `bigate_lib.py` — bi-encoder encoders (bekko/f2llm) + metric definitions.
- `run_bigate.py` — Pool-A runner (CoSQA/SO-QA/probe), `run_all.sh` driver.
- `build_soqa_pools.py` — SO-QA Pool-A builder (same recipe as `evalgate.py`).
- `prep_coreb.py` + `coreb_bigate.py` + `run_coreb.sh` — CoREB python-cosine.
- `ranks_{bekko,f2llm}_{cosqa,probe,soqa}.json`, `coreb_{bekko,f2llm}_t2c.json`.
- `metrics_gate.py` / `metrics_gate.txt` / `metrics_gate.json`, `run_*.log`.
