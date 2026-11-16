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
