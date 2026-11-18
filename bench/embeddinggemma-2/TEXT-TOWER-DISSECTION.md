# embeddinggemma-2 text tower — tensor-level dissection

Source: `jayyun98/embeddinggemma-2-text-270m` @ `main`, downloaded 2026-11-17.
`model.safetensors` **542,056,448 B** — byte-exact to the published size.
All numbers below read from the safetensors header and `config.json`, not the card.

## Provenance — verified, not assumed

`verification.json` (committed by the converter):

- `source_model: google/embeddinggemma-2`, revision `914f7f8914…`
- `parameter_count: 271002624` (our census: **271,002,648** — 24-param delta,
  consistent with per-layer scalars counted differently)
- `excluded_encoders_absent: true`, `runtime_weight_keys_match: true`
- Checks `search_english_korean`, `documents`, `code`: **`max_absolute_difference: 0.0`**,
  min cosine 0.9999998–0.9999999, shape `[2, 768]`
- MRL 128/256/512: `unit_norm: true`, max abs diff ≤ 3e-8
- Converted on CPU, float32, eager attention, transformers 5.19.0

So the weights are bit-identical to upstream. Any mismatch we see later is ours.

## Census

| | |
|---|---|
| Tensors | **413** |
| dtype | **BF16, all 413** (no fp32, no int8) |
| Params | **271,002,648** |

Budget split:

| Component | Params | bf16 on disk |
|---|---|---|
| `embed_tokens` [262144, 512] | 134,217,728 | 268 MB |
| `ple.per_layer_model_projection` [12288, 512] | 6,291,456 | 13 MB |
| transformer body (24 layers + norms + projection) | 130,493,464 | 261 MB |
| **total** | **271,002,648** | **542 MB** |

f32 after widening = **1,084 MB**. int4 = **136 MB**.

**Half the model is the vocabulary table.** That is also why the 262k vocab is
the single biggest quantization target and the most quality-sensitive tensor.

## Geometry

| | |
|---|---|
| `model_type` | `embedding_gemma2_text` |
| hidden | 512 |
| layers | 24 |
| q heads | 4 |
| kv heads | 2 (local) / **1 (global — from shape)** |
| head_dim | **256 local / 512 global** |
| FFN | 2048, activation **`gelu_pytorch_tanh`** (not SwiGLU) |
| vocab | 262,144 |
| `max_position_embeddings` | 262,144 |
| `rms_norm_eps` | 1e-6 |
| `sliding_window` | **512** |
| `layer_types` | 24 entries, **global at index 5, 11, 17, 23** (4 global / 20 local) |
| `attention_bias` | false |

### The two layer geometries, from shapes (the tiebreaker)

Layer 0 (`sliding_attention`) vs layer 5 (global):

| tensor | layer 0 | layer 5 |
|---|---|---|
| `q_proj` | [1024, 512] = 4×256 | [2048, 512] = 4×512 |
| `k_proj` | [512, 512] = **2×256** | [512, 512] = **1×512** |
| `v_proj` | [512, 512] = 2×256 | [512, 512] = 1×512 |
| `o_proj` | [512, 1024] | [512, 2048] |
| `q_norm` | [256] | [512] |
| `k_norm` | [256] | [512] |

So: **local layers are GQA-2 at head_dim 256; global layers are MQA-1 at
head_dim 512.** Same parameter count per projection, different head layout.
A port must branch on `is_global_layer(i)` for head counts *and* head width.

All 24 layers have **one identical signature — 17 tensors**. No layer is
structurally special; only the attention geometry changes.

### Per-layer tensor list (17)

```
input_layernorm.weight                  [512]
post_attention_layernorm.weight         [512]
pre_feedforward_layernorm.weight        [512]
post_feedforward_layernorm.weight       [512]
layer_scalar                            [1]
self_attn.q_proj.weight                 [1024|2048, 512]
self_attn.k_proj.weight                 [512, 512]
self_attn.v_proj.weight                 [512, 512]
self_attn.o_proj.weight                 [512, 1024|2048]
self_attn.q_norm.weight                 [256|512]
self_attn.k_norm.weight                 [256|512]
mlp.gate_proj.weight                    [2048, 512]
mlp.up_proj.weight                      [2048, 512]
mlp.down_proj.weight                    [512, 2048]
ple_block.per_layer_input_gate.weight   [512, 512]
ple_block.per_layer_projection.weight   [512, 512]
ple_block.post_per_layer_input_norm.weight [512]
```

**Four layernorms per layer**, not two. Gemma's sandwiched-norm pattern:
`input_layernorm` → attn → `post_attention_layernorm` → residual →
`pre_feedforward_layernorm` → MLP → `post_feedforward_layernorm` → residual.

### Top-level (non-layer) tensors

```
language_model.embed_tokens.weight                    [262144, 512]
language_model.ple.per_layer_model_projection.weight  [12288, 512]   = 24 × 512
language_model.ple.per_layer_projection_norm.weight   [512]
language_model.norm.weight                            [512]
language_model.embedding_projection.weight            [768, 512]     ← MRL 512→768
```

There is **no `lm_head`** — it is an encoder. `embedding_projection` is the
512→768 output projection, applied after mean-pool, before L2 normalise.

## PLE — the block nothing else has

Gemma's **Per-Layer Embeddings**. Per layer: `per_layer_input_gate`,
`per_layer_projection`, `post_per_layer_input_norm`; globally a
`per_layer_model_projection` [12288, 512] that produces a 512-d vector **per
layer** (24 × 512 = 12288 rows).

Mechanically it injects a layer-specific embedding into each block. **It is not
in any of the standard encoder templates** — Qwen3, BERT, ModernBERT have
nothing like it — so a hand-written port cannot copy a reference graph. This is
the single largest unknown in the burn port. Note the causal LM sibling
(`embeddinggemma-2-270m`) uses PLE to skip the huge vocab table per token; here
it is a per-layer conditioning signal.

## What this means for the burn/Vulkan port

Verified blockers, in order of severity:

1. **PLE block** — no burn template, no reference Rust implementation, semantics
   must be read from `transformers` source. Highest risk.
2. **Two attention geometries in one model** — head_dim 256 (20 layers) and 512
   (4 layers), GQA-2 vs MQA-1. burn's CubeCL attention requires equal q/kv head
   counts and the probe already had to expand 2→4 on the gemma-3n graph; MQA-1
   →4 would be a 4× KV expansion on the global layers.
3. **`gelu_pytorch_tanh`** MLP, not SwiGLU — differs from the Qwen3 template in
   `src/infer/burn_rt.rs`.
4. **Sliding window 512** on 20 of 24 layers — the mask is per-layer, not global.
5. **`layer_scalar`** per layer (Gemma-3n-style scale, applied to the residual).
6. **Mean pooling + 512→768 projection + L2** at the end — the projection is a
   real weight tensor, not a reshape.

The existing `src/infer/burn_rt.rs` is a **Qwen3** port (8 layers, SwiGLU,
last-token pooling, single geometry). Reusing it means keeping the burn plumbing
(loader, tensor upload, attention helper) and replacing everything model-specific.

## Reproduction

```bash
cd /media/ray/data/scratch/gemma-text
python3 - <<'EOF'
import struct, json
f=open('model.safetensors','rb'); n=struct.unpack('<Q',f.read(8))[0]
h=json.loads(f.read(n)); h.pop('__metadata__',None)
print(len(h), "tensors")
for k in sorted(h):
    if '.layers.0.' in k or '.layers.' not in k:
        print(f"{k:58s} {h[k]['shape']}")
EOF
```
