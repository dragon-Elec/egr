# Fused ettin-17m score head export — probe report

Date: 2026-11-15. Script: `bench/ettin-reranker/export_fused.py`.
Question: can the ettin-17m score head be appended to the backbone ONNX so one
fused ONNX's output *is* the score?

**Verdict: YES — graph surgery works, no torch required.**
Fused output matches the reference head to **max abs diff 1.6e-6** (< 1e-4
required) on 3 query/doc pairs.

## What was fused

The shipped `models/ettin-17m/model.onnx` is backbone-only (opset 18):
`input_ids, attention_mask -> last_hidden_state [B, S, 256]`.

The score head (sentence-transformers modules 2/3/4, weights in safetensors):
- **CLS pool** — `last_hidden_state[:, 0, :]` (modules.json `1_Pooling`, cls)
- **2_Dense** — `Linear(256→256)`, **no bias**, activation**GELU**exact**
- **3_LayerNorm** — `LayerNorm(256)`, scale+bias, `eps=1e-5`
- **4_Dense** — `Linear(256→1)`, bias, Identity activation

Appended as ONNX ops: `Gather(axis=1)+Reshape` → `MatMul` (d2ᵀ) → GELU
decomposition → `LayerNormalization` (axis=-1, eps=1e-5) → `MatMul`(w4ᵀ) →
`Add`(b4). Single output `score [B,1]`.

## Toolchain

`onnx` **graph surgery** (onnx 1.23.2, loaded/saved with the Python API +
`numpy_helper` initializers). No torch, no onnxscript — the head is four ops
with known weights, so surgery is exact and cheap. Verified with onnxruntime
1.27.0 (system site-packages; `models/ettin-17m/model.onnx` backbone re-run for
the reference). All commands run with `env -u ORT_DYLIB_PATH`.

Fused file: **/tmp/opencode/ettin-17m-fused.onnx, 67.60 MB** (backbone 67.33 MB
+ 0.26 MB head weights). Not committed (weights are gitignored).

## Two bugs found and fixed during the probe

1. **GELU scale inverted.** First attempt used `Div(x, 1/√2)` — that *multiplies*
   by √2. GELU needs `erf(x/√2)`, i.e. `Mul(x, 1/√2)`. Symptom: max diff 0.14,
   largest exactly where erf is steepest (x≈1). Fixed to `Mul(x, 0.70710678)`.

2. **`rerank_run.py`'s numpy head is not the architecture.** Its inline head
   reads `x * 0.5 * (1+erf(...)) @ d2.T`, and since `*` and `@` bind at equal
   precedence (left-assoc), Python applies GELU **before** the projection
   (`gelu(x) @ d2.T`). The sentence-transformers `Dense` module (and the fused
   graph) are linear-**then**-GELU. On the 3 probe pairs the two differ by up to
   **1.51** in score (vs ~8 magnitude) — large enough to reorder near-tied
   docs. `export_fused.py` uses the architecturally correct order; the fused
   graph matches *that* to 1.6e-6.

   **Follow-up (out of scope for this lane, flagged to the orchestrator):**
   `bench/ettin-reranker/rerank_run.py`'s `Ettin.head` should be corrected to
   `gelu(x @ d2.T)` — any eval-gate rank produced with it is suspect near ties.

## Reproduction

```bash
env -u ORT_DYLIB_PATH /tmp/opencode/export-probe/bin/python \
  bench/ettin-reranker/export_fused.py \
  --model models/ettin-17m --out /tmp/opencode/ettin-17m-fused.onnx
# -> max abs diff = 1.613e-06  (PASS < 1e-4)
```
