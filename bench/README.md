# bench/ — benchmark artifacts that outlived their probes

Measured evidence, reusable harnesses, and reference charts that are worth
more than the `/tmp` directories they were born in. `/tmp` is volatile; this
is not. **Nothing here is part of the shipped binary** — it is the evidence
behind decisions, kept so a future lane can re-run or re-examine them
without rediscovering anything.

## Decisions

`docs/ADR-001-burn-gpu.md` — why egr alpha targets burn/cubecl on Vulkan
instead of ONNX Runtime for GPU inference, what burn does and does not provide
(no integer GEMM on any backend), the measured Polaris/RX 580 capability
matrix, and the six gates that must pass before it ships. Read it before
proposing any inference-backend change.

## Layout

```
bench/
  README.md                     this file
  ettin-reranker/               ettin-17m/32m reranker probe (2026-11-14)
    common.py, bench.py         the harness (attention-budget batching,
    rerank_run.py, evalgate.py  RAM gates, one model per process)
    sha256.txt                  model file hashes (source repos + downloads)
    results/
      REPORT.md                 consolidated findings + headline table
      results_m17_{i8,fp32}.json    per-run raw numbers
      results_m32_{i8,fp32}.json
  data/                         real labeled retrieval datasets (CoIR)
    cosqa-*.parquet             CoSQА corpus/queries/qrels
    csn-py-*.parquet            CodeSearchNet-python corpus/queries/qrels
    pools_*.json, subset_*.json candidate pools + corpus subsets (built once)
  nanobeir/                     NanoBEIR, 13 English tasks (general retrieval)
  coir/                         CoIR per-task datasets (code retrieval)
  fetch-benchmarks.py           re-fetches both families, size-capped
  references/
    ettin-mteb-charts/          MTEB(eng,v2) reranker charts (6 first-stage
                                pairings) — the source of the "static + CE
                                rerank gains most" finding
    mice/                       MICE architecture + Pareto-front figures
```

## The datasets (re-downloadable; gitignored — see data/.gitignore)

From CoIR (`https://github.com/CoIR-team/coir`, HF org `CoIR-Retrieval`):

| local file | HF dataset | config | split |
|---|---|---|---|
| cosqa-corpus.parquet | `CoIR-Retrieval/cosqa` | — | corpus |
| cosqa-queries.parquet | `CoIR-Retrieval/cosqa` | — | queries |
| cosqa-qrels-test.parquet | `CoIR-Retrieval/cosqa` | — | qrels (test) |
| csn-py-corpus.parquet | `CoIR-Retrieval/codesearchnet` | python | corpus |
| csn-py-queries.parquet | same | python | queries |
| csn-py-qrels-test.parquet | same | python | qrels (test) |

The `pools_*.json` / `subset_*.json` files are derived (built by the eval
harness); regenerate or reuse as-is.

## What lives where for models

Probe models are staged under `models/` with the same convention as every
other backend: weights **gitignored**, `SHA256SUMS` **tracked**.

```
models/ettin-17m/   fp32 model.onnx (67 MB), model_quint8_avx2.onnx,
                    tokenizer.json, ST score-head safetensors, SHA256SUMS
models/ettin-32m/   same, 128 MB fp32
```

Source repos: `cross-encoder/ettin-reranker-{17m,32m}-v1` (the ONNX there is
**backbone-only**; the score head — CLS → Dense/GELU → LayerNorm → Dense→1 —
lives in the `*_model.safetensors` modules and must be replicated by any
consumer, as the probe did in numpy).

## The rule this folder exists to enforce

If a probe produces something a future person will want — raw numbers,
harness code, a dataset subset, a reference chart — it moves **here** before
the lane closes. `/tmp/opencode/` is scratch; this is the record.

## Benchmark datasets for static-model evaluation

Two families, added 2026-11-18 because **nothing we held could reproduce a
single published number** for any candidate static model. The bekko-static
blog reports NanoBEIR-en / MNanoBEIR / MMTEB; potion-code-16M-v2 reports CoIR
AVG. We held the underlying CoIR tasks but not CoIR's own task set or the
English general-retrieval axis, so every comparison beyond bekko's self-published
table was unavailable to us.

Re-fetch both with `python3 bench/fetch-benchmarks.py` (size-capped at 100 MB
per dataset; over-cap ones are named and skipped, never half-pulled).

### `nanobeir/` — general PC use, English

`zeta-alpha-ai/Nano*`, 13 tasks, **30.0 MB total**. These are the exact tasks
the bekko-static card averages for NanoBEIR-en (13 tasks, 649 queries), so a
number measured here is directly comparable to its 53.71.

Verified: **56,723 corpus documents, 649 queries, 5,563 qrels** across the 13
tasks — the 649 matches the card's stated query count exactly, which is how we
know this is the same evaluation the 53.71 was measured on.

```
task                 corpus  queries  qrels      task                 corpus  queries  qrels
NanoArguAna           3,635       50     50      NanoNFCorpus          2,953       50  2,518
NanoClimateFEVER      3,408       50    148      NanoNQ                5,035       50     57
NanoDBPedia           6,045       50  1,158      NanoQuoraRetrieval    5,046       50     70
NanoFEVER             4,996       50     57      NanoSCIDOCS           2,210       50    244
NanoFiQA2018          4,598       50    123      NanoSciFact           2,919       50     56
NanoHotpotQA          5,090       50    100      NanoTouche2020        5,745       49    932
NanoMSMARCO           5,043       50     50
```

Each task is `corpus/`, `queries/`, `qrels/` — one parquet each. Nano versions
are stratified subsets of BEIR, small enough to re-run on every model change.

### `coir/` — code retrieval

`CoIR-Retrieval/<task>-{qrels,queries-corpus}`, the benchmark potion-code-16M-v2
reports its 39.08 AVG on. Fetched under the 100 MB cap, verified row counts:

| task | corpus | queries | test qrels | disk |
|---|---|---|---|---|
| synthetic-text2sql | 105,851 | 105,851 | 5,851 | 38.1 MB |
| CodeSearchNet-php | 267,725 | 268,237 | 14,014 | 83.1 MB |
| CodeSearchNet-go | 182,440 | 182,735 | 8,122 | 44.3 MB |
| CodeSearchNet-java | 180,866 | 181,061 | 10,955 | 58.9 MB |
| CodeSearchNet-javascript | 64,854 | 65,201 | 3,291 | 24.1 MB |
| CodeSearchNet-ruby | 27,570 | 27,588 | 1,261 | 8.9 MB |
| apps | 8,765 | 8,765 | 3,765 | 9.0 MB |
| codetrans-contest | 1,008 | 1,008 | 221 | 1.1 MB |
| codetrans-dl | 816 | 816 | 180 | 0.3 MB |

Layout is `<task>/corpus/data/{corpus,queries}-*.parquet` plus
`<task>/qrels/data/{train,test}-*.parquet`. Note the CodeSearchNet corpus sizes:
these are the only benchmarks in the repo at realistic repository scale
(180k-268k documents), which is what makes them the discriminating ones — the
CoREB corpus is 1,744 documents and retrieval over that is nearly free.

`coir-qrels/` holds the two qrels files for tasks whose queries+corpus we
already had under `bench/cosqa/` and `bench/stackoverflow-qa/` — without them
StackOverflow-QA cannot be scored at all, since we held the pairs but not the
labels.

**Skipped, over the 100 MB cap** (fetch individually if a gate ever needs them):

```
codefeedback-st      175.1 MB     codefeedback-mt       169.1 MB
CodeSearchNet-ccr-python 116.0 MB
```

The two CodeFeedback tasks matter most for egr's shape (natural-language query →
code) and are the ones to fetch by hand if the static seat is ever re-decided.

### The caveat that applies to both families

These are nDCG@10 benchmarks. egr's static leg is a **stage-1 recall filter** —
its job is to put the right chunk into the top-28 union so the cross-encoder can
rerank it, and recall@k is not what these datasets are scored on. Record
recall@28 alongside nDCG@10 or the comparison answers the wrong question.
