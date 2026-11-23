# Provenance: hs-rerank-1 ("hs1")

The judge seat of `egr quick`. Verified 2026-11-23.

## Source

    https://huggingface.co/hindsight-ai/hs-rerank-1/tree/main

Nothing about this model was recorded in the repo before this file, which is
how the weights were lost once already: a copy staged in scratch on 2026-11-17
was gone by 2026-11-23, and no upstream id existed anywhere in the tree to
fetch it again. An artifact whose origin is not written down is an artifact we
cannot rebuild.

## What was taken

| file | bytes | sha256 |
|---|---|---|
| `model.safetensors` | 227,593,826 | `4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782` |

That hash matches the prefix/suffix recorded for the Nov-17 staging
(`4a3b0d9a…7282`), so this is the same artifact the burn probe measured, not a
re-export.

The weights themselves are gitignored (`.gitignore` whitelists only this file
and `SHA256SUMS` in this directory). `SHA256SUMS` carries the hash, so a future
fetch can prove it got the same bytes.

## Shape, read from the file's own header (not from the card)

54 tensors, **all F16**, `__metadata__ = {format: pt}`.

- `model.embeddings.tok_embeddings.weight` F16 `[256000, 384]` — 196.6 MB of the
  227.6 MB total, i.e. **86% of this model is a lookup table**.
- 8 layers × 6 tensors: `attn_norm.weight` `[384]`, `attn.Wqkv.weight`
  `[1152, 384]` (**fused** q/k/v), `attn.Wo.weight` `[384, 384]`,
  `mlp_norm.weight` `[384]`, `mlp.Wi.weight` `[2304, 384]` (**fused**
  gate+up, 2×1152), `mlp.Wo.weight` `[384, 1152]`.
- `model.embeddings.norm.weight` `[384]`, `model.final_norm.weight` `[384]`,
  `head.dense.weight` `[384, 384]`, `head.norm.weight` `[384]`,
  `classifier.weight` `[1, 384]`, `classifier.bias` `[1]`.
- **No position-embedding tensor**, which confirms `position_embedding_type:
  "sans_pos"` from `config.json` — do not invent a learned position table.
- **No bias tensors in the body.** ModernBERT is bias-free; `classifier.bias` is
  the only one.

## Two facts that matter for a burn implementation

1. **`src/infer/safetensors.rs` cannot convert F16.** It sizes `F16` at 2 bytes
   (`:102`) but `read_f32` (`:145-166`) converts only `BF16` and `F32`; `F16`
   falls through to the `unsupported dtype` arm. BF16→f32 is a bit shift and
   exact; **F16 needs a real half decode** (sign/exponent rebias/mantissa,
   including subnormals). Since every tensor in this file is F16, that decode is
   a hard prerequisite, not an optimisation.
2. **A cross-encoder's gate is LOGITS, not vectors.** `numerics::GATE_MIN_COSINE`
   compares embeddings and does not apply to hs1. The gate is logit cosine,
   exact ranking agreement, and max absolute logit delta against ORT on the
   banked pair fixtures.

## Why this model is fast

`113.8M` params total but only ~15.5M do work per forward — 98.3M of them are
the vocabulary table, which is an array index. Its speed comes from a small
active body (8 layers at width 384, 5 of 8 layers attending only ±128 tokens),
not from being well packaged.
