# ettin-reranker probe — 2026-11-14

Baseline to beat (this box, egr quick, f2llm-80m, ≤28 candidates): 2.42 s.

Runtime: ONNX Runtime 1.27.0 CPU (system onnxruntime, same engine family egr
links), Python 3.12, intra_op=6 / inter_op=1, one model per process,
`env -u ORT_DYLIB_PATH` on every run. Attention-budget batching identical to
egr's EGR_ATTENTION_UNITS=1e6 (sort by len, sub-batch rows×max_len² ≤ 1e6) —
the same constraint f2llm's 2.42 s ran under. 28 pairs = 1 correct chunk +
27 corpus distractors from probe/queries.tsv + probe/corpus, deterministic
seeds, identical pairs across every run.

## Headline table

| model | file | size | load ms | 28-pair ms (whole-chunk / slice) | single-pair ms | peak RSS | spot-check top-1/top-3 (of 16 q×shape) |
|---|---|---|---|---|---|---|---|
| ettin-17m | repo `onnx/model_quint8_avx2.onnx` | 17.1 MB | 605 | **3627 / 656** (22 / 9 sub-batches) | 309 / 80 | 434 MB | 7/16 · 8/16 |
| ettin-17m | repo `onnx/model.onnx` (fp32) | 67.3 MB | 266 | 3474 / 654 (22 / 9) | 298 / 83 | 477 MB | 8/16 · 8/16 |
| ettin-32m | `onnx/model_quint8_avx2.onnx` | 32.4 MB | 239 | **7660 / 1513** (22 / 9) | 585 / 101 | 538 MB | 8/16 · 9/16 |
| ettin-32m | `onnx/model.onnx` (fp32) | 127.7 MB | 485 | 7503 / 1554 (22 / 9) | 577 / 110 | 645 MB | 8/16 · 12/16 |

(chunk/slice: whole ~2000-char chunks pad to 2018 tokens; ~660-char slices pad
to 678. 28×2018² = 14.6× over the attention budget → 22 sub-batches; slices
= 9. That asymmetry is real: it is what minified/dense-prose corpora look
like. single-pair = chunk shape / slice shape.)

## Fidelity (int8 vs fp32, 16 sets × 28 scores, identical inputs)

| model | max abs delta | mean abs delta | Spearman per-set min / median | top-1 same | top-3 overlap |
|---|---|---|---|---|---|
| 17m | 5.12 | 1.32 | 0.33 / 0.645 | 7/16 | 12/16 |
| 32m | 4.55 | 1.55 | 0.33 / 0.644 | 10/16 | 13/16 |

The `model_quint8_avx2` export is noticeably lossy on ranking order, not just
score scale. fp32 int8-comparison numbers above use the same seeds.

## Key commands

- fetch: `curl -sL https://huggingface.co/cross-encoder/ettin-reranker-<17m|32m>-v1/resolve/main/{onnx/model.onnx,onnx/model_quint8_avx2.onnx,tokenizer.json,...}`
- bench: `timeout 420 env -u ORT_DYLIB_PATH ./venv/bin/python bench.py m17 model_quint8_avx2.onnx --tag m17_i8` (one per variant; RAM gate `free -h` before each)

## Findings / caveats

- The official ONNX is **backbone-only** (`last_hidden_state` out). The score
  head (CLS pool → Dense+GELU → LayerNorm → Dense→1) lives in the sentence-
  transformers safetensors modules; applied here in numpy. An egr integration
  must replicate or bundle that head.
- fp32 and int8 latency are ~equal on this box (int8's DynamicQuantizeMatMul
  gains nothing at 256/384 hidden size). **Run fp32 for fidelity; int8 buys
  only file size.**
- Neither model beats f2llm-80m's 2.42 s on the whole-chunk shape (17m best
  3.47 s). On the slice shape 17m is ~6× faster than whole-chunk (0.65 s),
  which suggests the winning shape is slice-then-rerank — but the spot-check
  says slices rank *worse* than whole chunks for 17m, better-ish for 32m.
- Spot-check is directional only (8 queries × 2 shapes, distractors not
  retrieved candidates); ranks median ~top-8; do not read it as a quality gate.
- ORT version skew: 1.27 (probe) vs 1.31 (egr links). Same engine, but note it.
- No gates paused or skipped runs (all `free -h` checks passed ≥1.3 GB free,
  ≥2.8 GB available incl. the 32m fp32 ≥2 GB gate).
