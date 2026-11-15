# bekko-embedding-v1 — a8m + a25m (single report)

Author: Yuichi Tateno (@hotchpotch). MIT. Paper: arXiv:2607.25180
("Bekko Embedding: Parameter-Efficient Multilingual Retrieval with Ultra-Compact Encoders").
Source: HF model cards, HF training blog, arXiv paper (read 2026-11-15). Card/training numbers,
**not measured in egr**. Third sibling (static seat) covered in §8.

---

## 1. What they are

| | a8m | a25m |
|---|---|---|
| HF id | `hotchpotch/bekko-embedding-v1-a8m` | `hotchpotch/bekko-embedding-v1-a25m` |
| Active params (AP) | **7,671,168** (7.67M) | **24,930,432** (24.93M) |
| Total params | 105,975,168 | 123,234,432 |
| Safetensors dtype | BF16 | F32 |
| Layers | 4 | 13 |
| Hidden | 384 | 384 |
| Output dim | 384 (MRL → 256/128/64) | 384 (MRL → 256/128/64) |
| Max seq | 8,192 tok | 8,192 tok |
| Pooling | mean | mean |
| Query/doc prefix | **none** | **none** |
| License | MIT | MIT |
| Created | 2026-07-07 | 2026-07-19 |
| Downloads / likes | 5,704 / 31 | 5,321 / 37 |
| Compact ONNX artifact | **124 MiB** | **190 MiB** |

Both are **dense bi-encoders** (`ModernBertModel`, `model_type: modernbert`), symmetric —
queries and docs go through the identical `encode()` call, no role prefixes (paper §3.4: prefix
variants differed ≤0.003 on dev eval, so dropped for API simplicity).

## 2. Architecture — AP, and why the headline number is small

**Active Parameters (AP)** = the weights every token passes through (transformer blocks, norms,
pooling) — *excluding* the token-embedding table. The table is a static lookup (one row read per
token, no matmul), so it inflates disk/RAM but not FLOPs. This is the paper's chosen efficiency
axis (following Kaplan scaling-law "N excludes vocab/positional embeddings" and ALBERT's
factorized embedding). It is *not* the MoE sense of "active params" — bekko is dense, all AP run
per token.

- mmBERT-small vocab = 256,000 × 384 ≈ **98M params sit in the embedding table** — that is the
  entire gap between a8m's 106M total and 7.67M AP.
- a25m: 123M total, 98M table, ~25M AP.
- Base: `jhu-clsp/mmBERT-small` (ModernBERT arch, pretrained on 3T tokens, 1800+ languages).
  Not distilled — **structural layer pruning only**, then trained as base model.

**Pruning (paper §3.2, §6.1):**

| | mmBERT-small | a8m | a25m |
|---|---|---|---|
| Layers | 22 | **4** | **13** |
| Kept indices | — | **[0,1,2,18]** | **[0–11,18]** |

Three selection rules: keep early contiguous layers; preserve the ModernBERT
**Global-Local-Local (G-L-L)** rhythm (layers 0,3,6,9,12,15,18,21 = Global, rest = Local ±128);
include **≥1 deep Global layer**. Ablation finding: keeping deep Global **layer 18** beats keeping
the final layer (21). G-L-L rhythm: pruned a8m = 2 global / 4 layers; a25m = **5** global / 13
(verified against the config's explicit `layer_types` array — see §7b).

**RoPE theta = 160,000** (mmBERT sets it equal on Global & Local layers; stock ModernBERT uses
10k on Local) — cited as a plausible contributor to long-input robustness. Pruned checkpoints are
**not** released as usable embedders; they are bases (`…-pt` repos) for contrastive training.

## 3. Training (paper §3.3–3.5)

Two-stage contrastive learning, **no teacher / no distillation**:

- **Stage 1** — ~1.11B multilingual pairs (1,863 subsets used; released as
  `bekko-embedding-v1-unsupervised`; ~0.48B doc_doc + ~0.66B query_doc), max_seq 512, batch 8192.
  ~0.16B of the pairs are synthetic queries from two synthesizers: Qwen3.5-35B-A3B (quality,
  ~39M pairs) + own `query-crafter-multilingual` (Qwen3-1.7B, speed, ~0.12B pairs).
- **Stage 2** — hard negatives (released: `bekko-embedding-v1-hard-negatives`), max_seq 512/8192
  split into token-length groups (batch 1152 short / 192 long), up to 7 hard negs per example.
  Same stage-2 mixture for both models.
- **Loss**: masked contrastive (Qwen3-Embedding lineage) — a negative whose score exceeds the
  positive by >margin `m` is treated as a false negative and masked out. Bekko's twist: *explicit*
  hard negatives are exempt from masking and always kept in the denominator. Direction branches by
  pair type: bidirectional for symmetric doc_doc, unidirectional for query_doc. τ=0.03, m=0.1→0.01.
- **GradCache** for batch 8192 on one GPU (gradient caching, exact full-batch in-batch negatives).
- **MRL**: MatryoshkaLoss at dims [384,256,128,64], weights [1.0,0.3,0.15,0.1].
- **QAT**: auxiliary loss on int8/ubinary *pseudo-quantized output embeddings* (weights never
  quantized in training) so the representation survives output quantization.
- **Hardware**: a **single** RTX PRO 6000 Blackwell Max-Q (96 GB) — ~3 days a8m, ~8 days a25m.
  (BGE-M3 used up to 96 GPUs; mGTE 32; E5 up to 64.) RTX 5090 expected to work with smaller
  gradient-cache mini-batch, untested.
- a8m and a25m differ in LR, grad-cache settings and a25m's stage-1 checkpoint merge — the paper
  states comparisons between them are of **two released configs, not controlled AP scaling**.

## 4. Benchmark results

### 4a. Official MMTEB Multilingual v2 — 131 tasks (paper §5.1, card) — primary, independent

| Model | AP | Mean | **Retrieval** | Rerank | Bitext | STS |
|---|---|---|---|---|---|---|
| **bekko-a8m** | **7.7M** | **56.7** | **56.2** | 60.6 | 73.1 | 71.6 |
| **bekko-a25m** | **24.9M** | **58.3** | **57.5** | 61.6 | 75.4 | 73.4 |
| mE5-small | 21.6M | 56.4 | 50.9 | 60.4 | 69.4 | 71.7 |
| mE5-base | 26M | 57.0 | 52.7 | — | — | — |
| granite-97m-multilingual-r2 | 28.3M | 51.9 | 60.3 | 59.4 | 44.2 | 65.6 |
| arctic-embed-l-v2.0 | 311.8M | 57.0 | 58.4 | 63.7 | 64.1 | 70.1 |
| gte-multilingual-base | 113.3M | 58.3 | 57.2 | 60.7 | 71.8 | 72.9 |
| mE5-large | 303.9M | 58.6 | 53.7 | 62.9 | 73.8 | 73.3 |
| bge-m3 | 311.8M | 59.6 | 54.6 | 62.8 | 79.1 | 74.1 |
| embeddinggemma-300m | 106.3M | 61.2 | 62.5 | 63.3 | 64.4 | 74.7 |
| harrier-oss-v1-270m | 100.3M | 66.6 | 66.4 | 61.9 | 81.5 | 75.4 |

Stage-1-only reference (`-pt`): a8m Mean 55.0→56.7, Reranking **42.3→60.6**; a25m 56.7→58.3,
44.4→61.6. Retrieval is the optimised column; Mean(Task) is mid-pack by design.

Above a25m on **Retrieval**: granite family (97m 60.3 / 311m 65.2), embeddinggemma 62.5,
harrier-270m 66.4, arctic 58.4 — all 4×–12× its AP *except* granite-97m (1.14×).

### 4b. HAKARI-Bench (card) — auxiliary, author-maintained

| Model | AP | Overall | MNanoBEIR | NanoMMTEB-v2 | NanoRTEB | NanoLongEmbed | NanoCoIR |
|---|---|---|---|---|---|---|---|
| bekko-a8m | 7.7M | 0.545 | 0.527 | 0.503 | 0.550 | 0.682 | 0.747 |
| bekko-a25m | 24.9M | 0.570 | 0.549 | 0.494 | 0.594 | 0.706 | 0.786 |
| mE5-small | 21.6M | 0.517 | 0.512 | 0.445 | 0.471 | 0.501 | 0.692 |
| granite-97m-r2 | 28.3M | 0.525 | 0.505 | 0.531 | 0.567 | 0.659 | 0.780 |
| harrier-270m | 100.3M | 0.555 | 0.523 | 0.522 | 0.550 | 0.617 | 0.789 |
| granite-311m-r2 | 110.3M | 0.569 | 0.543 | 0.577 | 0.606 | 0.695 | 0.814 |
| gte-m-base | 113.3M | 0.563 | 0.527 | 0.486 | 0.558 | 0.669 | 0.753 |
| mE5-large | 303.9M | 0.565 | 0.560 | 0.484 | 0.556 | 0.505 | 0.747 |
| bge-m3 | 311.8M | 0.577 | 0.557 | 0.485 | 0.536 | 0.653 | 0.692 |

a25m >= a8m on MNanoBEIR/NanoRTEB/NanoLongEmbed/NanoCoIR; the NanoMMTEB-v2 simple-mean reversal
(a8m 0.503 > a25m 0.494) is **3 outlier tasks** (incl. 8K passkey); a25m wins 14/18 tasks and the
rank-aggregated Borda order.

### 4c. Long context (paper §5.3)

- **NanoLongEmbed**: BM25 **0.822** beats every dense model; among dense, a25m **0.706 is 1st**
  (a8m 0.682 3rd). Per-task a25m: 2WikiMultihopQA 0.873, SummScreenFD 0.969, Needle 0.688,
  Passkey 0.752, NarrativeQA 0.480, QMSum 0.474.
- **NanoMLDR**: BM25 0.740 best; dense order gte-m-base 0.681 > bge-m3 0.662 > a25m 0.571.
  Bekko avoids MLDR-family training data deliberately and still beats mE5-large (0.438) by +0.11.
- mE5's 512-token cap is the reason the e5 family collapses here (mE5-large avg 0.505 on NanoLongEmbed).

### 4d. Languages (paper §5.2/App G)

a25m beats mE5-small **and** BM25 in all 14 MNanoBEIR languages; beats bge-m3 in English,
Portuguese, Arabic. Largest single-language deficit to bge-m3 = 0.026. Weakest of the 14:
**Thai, Arabic, Serbian**. 100+ languages claim rests on stage-1 data coverage (1,600+ language
pairs from NLLB/CCMatrix, Wikipedia 314 langs, news 47–134), corroborated by BitextMining (75.4,
3rd in set).

### 4e. Head-to-head with granite-97m-r2 (closest AP rival, 28.3M)

granite-97m wins: MMTEB Retrieval (60.3 vs 57.5), NanoMMTEB-v2 (0.531 vs 0.494), MMTEB Clustering.
a25m wins: MMTEB Mean (58.3 vs 51.9), Bitext (75.4 vs 44.2), STS (73.4 vs 65.6), MNanoBEIR,
HAKARI Overall, both long-input benchmarks. granite-97m is sharply retrieval-specialised.

## 5. Speed (card + paper §7.2)

Document throughput, Natural Questions text, batch 64, max_len 512; CPU = OpenVINO, CUDA = fp16 + FA2:

| Model | AP | x86 (7950X) | Pi 5 | M4 | RTX 5090 |
|---|---|---|---|---|---|
| **bekko-a8m** | 7.7M | **364** | **33** | **592** | **5,561** |
| mE5-small | 21.6M | 226 | 19 | 370 | 3,746 |
| **bekko-a25m** | 24.9M | 134 | 10.5 | 351 | 4,006 |
| granite-97m-r2 | 28.3M | 125 | 10.0 | 286 | 3,917 |
| granite-311m-r2 | 110.3M | 38 | 2.9 | 106 | 2,159 |
| mE5-large | 303.9M | 21 | 1.5 | 67 | 1,318 |
| bge-m3 | 311.8M | — | — | 78 | 1,324 |

a8m is fastest on **every** device tested. Browser: a8m WebGPU 187 / WASM 51 docs/s;
a25m 89 / 16.

**Runtime caveat, important:** CPU numbers are all OpenVINO. Author's caveat — AP alone does not
explain throughput: mE5-small has 87% of a25m's AP but 1.7× its CPU throughput, and the author
*suspects* (explicitly "interpretation, not a measured result") that ModernBERT's kernel-oriented
efficiency work maps less cleanly onto CPU backends than a plain XLM-R-style encoder.

## 6. Truncation & quantization (card)

HAKARI Overall; Δ vs 384-dim float:

| Setting | a8m | a25m |
|---|---|---|
| 384 float (default) | 0.545 | 0.570 |
| 256 float | 0.536 (−1.76%) | 0.562 (−1.35%) |
| 128 float | 0.507 (−7.05%) | 0.535 (−6.17%) |
| 64 float | 0.450 (−17.51%) | 0.485 (−14.96%) |
| int8, no rescore | 0.515 (−5.48%) | 0.556 (−2.43%) |
| int8 + rescore | 0.545 (−0.04%) | 0.570 (−0.03%) |
| binary, no rescore | 0.475 (−12.93%) | 0.498 (−12.56%) |
| binary + rescore | 0.543 (−0.44%) | 0.568 (−0.38%) |

## 7. Artifacts / repo (HF API, 2026-11-15)

Both model repos ship the **full runtime matrix**: `model.safetensors`, `onnx/model.onnx`
(default = int8 embedding table + fp32 transformer), a family of `onnx/model_*_not_recommended`
(fp32/O1–O3/fp16/qint8-arm64/qint8-avx512/quint8-avx2), and `openvino/openvino_model.*`
(+fp16/fp32/qint8 variants). a8m also carries `cli_args.json` + `eval_result.json`.

- **int8 here = the token-embedding table only** (row-wise), transformer weights stay fp32.
  Release check: cosine ≥ 0.9994 vs PyTorch. Transformer-weight qint8 files exist but are
  **experimental, not recommended** — quality loss was "severe" per the author.
- Runtime guidance (card): **OpenVINO for native CPU** (author: ~5.5× a8m / 6.1× a25m vs ORT on
  Ryzen 7950X, 1.9× on Pi 5), MPS for Apple, SDPA/FA2 for NVIDIA, ONNX/Transformers.js for browser.
  Verbatim: *"For native CPU inference, we do not recommend ONNX Runtime; use OpenVINO instead."*
- Packaging: TEI-servable, GGUF (BF16/F16/Q8_0; Q8_0 recommended for CPU), Ollama tags.
- Separate repos: `-a8m-GGUF`, `-a25m-GGUF`, `-a8m-pt` / `-a25m-pt` (pruned bases),
  `bekko-embedding-web` (browser Space), datasets `-unsupervised` + `-hard-negatives`,
  `query-crafter-multilingual`, `HAKARI-Bench`.

## 7b. Repo files, read raw (2026-11-15)

Not filenames — the actual contents of `config.json`, `modules.json`, `1_Pooling/config.json`,
`config_sentence_transformers.json`, the static repo's `bekko_static_backend.py` + training scripts,
and `backend_manifest.json`.

### Contextual models — structure

- **`modules.json` (both) = exactly two modules**: `sentence_transformers.models.Transformer`
  (path "") + `sentence_transformers.models.Pooling` (path `1_Pooling`). **No Dense, no Normalize,
  no projection head** — so the graph emits mean-pooled 384-dim *un-normalized* vectors and cosine
  is applied at search time. This is what "bi-encoder, not a reranker" looks like structurally;
  contrast memory #3124, where ettin's judging head is a separate numpy module outside the graph.
- `1_Pooling/config.json`: `pooling_mode_mean_tokens: true`; cls / max / weightedmean / lasttoken
  all `false`; `include_prompt: true`.
- `config_sentence_transformers.json`: `prompts: {"query": "", "document": ""}`,
  `default_prompt_name: null`, `similarity_fn_name: "cosine"` — the empty prefix is confirmed at the
  config level, not only in card prose.
- **a8m** `config.json` (`ModernBertModel`): hidden 384, **6 heads**, intermediate 1152, 4 layers,
  vocab 256,000, `local_attention: 128`, **`global_attn_every_n_layers: 3`**, `max_position_embeddings:
  8192`, `position_embedding_type: "sans_pos"`, `global_rope_theta = local_rope_theta = 160000`,
  `dtype: bfloat16`.
- **a25m** `config.json`: same surface, 13 layers, `dtype: float32`, and an **explicit
  `layer_types`**: `[full, sliding, sliding, full, sliding, sliding, full, sliding, sliding, full,
  sliding, sliding, full]` → **5 global / 8 sliding**. It also carries a `rope_parameters` block
  naming `full_attention` / `sliding_attention` separately.
- **The pruning preserves the G-L-L rhythm by renumbering.** Retained originals {0,18} land at new
  positions 0 and 3 — exactly what the periodic `global_attn_every_n_layers: 3` mask produces. Same
  for a25m (globals at 0,3,6,9,12). That is why a8m needs only the periodic field while a25m spells
  the array out: both are the standard every-3rd-layer pattern, just applied to the pruned stack.
- Both: `norm_bias: false`, `attention_bias: false`, `mlp_bias: false`, `hidden_activation: "gelu"`,
  `layer_norm_eps: 1e-05`, `attention_dropout: 0.0`.

### Static model — real code

- `modules.json` = **one** module, `...modules.static_embedding.StaticEmbedding`. No transformer
  module at all.
- `bekko_static_backend.py` (8,883 B, sha256 `fb61a3c2…`) — a custom remote-code loader that exists
  only because the built-in `StaticEmbedding` does not route `backend=`. **The ONNX files themselves
  are loadable with no Python**: inputs `input_ids` + `attention_mask`, output `sentence_embedding`,
  and **mean pooling is inside the graph** — `forward()` copies the session output straight through,
  no pooling in Python. egr could drive these with the `ort` + `tokenizers` crates directly.
- Tokenizer handling that must be replicated: `tokenizer.no_padding()` and
  **`add_special_tokens=False`** (no CLS/SEP), plus length-bucketed batching with
  `token_budget = 32768` (rows × max_len capped — the same *idea* as egr's attention-unit budget).
- **One ONNX per dimension**: `model_{fp16,int8}_dim{32,64,128,256,512,1024}.onnx`. The dimension is
  baked into each export; there is no runtime `truncate_dim` for the ONNX path. Manifest: per-file
  sha256, `storage_precisions: [fp16, int8]`, **`compute_precision: "fp32"`**. `model_int8_dim512.onnx`
  = 103,200,965 B = 200,000 × 512 int8 + ~800 KB overhead → int8 is the table only, activations fp32
  (same scheme as the contextual models).
- `training_scripts/`: `train_model.py` (standalone trainer, ~strict config validation),
  `train_tokenizer.py`, `export_fp16.py`, `mnrl-full.yaml`. The YAML is the reproducible recipe:
  MNRL τ=0.03, **batch 16,384**, **lr 0.25**, 1 epoch, MRL dims `[32,64,128,256,512,1024]` weights
  `[0.025,0.05,0.1,0.15,0.3,1.0]`, `max_seq_length 512` → `final_max_seq_length 32768`,
  `shared_id_block_size 8192` (in-batch dedup, matching the paper's no-duplicate-block design).
  The trainer also knows an **unreleased `sse` architecture** and optional `porter/snowball/lemma`
  text preprocessing; v1 ships `text_preprocessing: none`.
- `export_fp16.py` asserts the checkpoint holds exactly one tensor, `{"embedding.weight"}`, and
  casts it to fp16 — the model really is one table and nothing else.

## 7c. ONNX graph I/O — read from the actual files (byte-range fetch, 2026-11-15)

Fetched the first 256 KB of each `.onnx` (these are 103–200 MB; never pull them whole on this box)
and scanned the protobuf header for input/output tensor names and op types. **The two model classes do
NOT export the same graph shape** — this is the single most important integration fact in the report.

| | a8m default `onnx/model.onnx` | static `model_int8_dim512.onnx` |
|---|---|---|
| inputs | `input_ids`, `attention_mask` | `input_ids`, `attention_mask` |
| **output** | **`last_hidden_state`** | **`sentence_embedding`** |
| pooling in graph? | **NO** | **YES** |
| ops seen in header | MatMul, LayerNormalization, Embedding, Gather, Div, Softmax, Add | Gather, Div |

**Contextual models (a8m/a25m): the ONNX is the ENCODER ONLY.** It emits per-token
`last_hidden_state` `[batch, seq, 384]`; the mean-pooling + normalization happen **outside the graph**,
in the sentence-transformers `Pooling` module (the `1_Pooling` module in `modules.json`). Confirmed
independently by the card's own Transformers.js example, which passes `{ pooling: "mean",
normalize: true }` to the JS pipeline — pooling is a caller-side step. **An egr integration must
mean-pool over the attention mask and L2-normalize itself.**

**Static model: the ONNX is the WHOLE pipeline.** It emits the final `sentence_embedding`
`[batch, dim]` directly; `bekko_static_backend.py` reads that output and copies it through with zero
pooling in Python. So the static artifact is a drop-in graph — no head to reimplement.

Evidence strength: the output-name difference is decisive (`sentence_embedding` present in the static
header, absent in the contextual one) and cross-checks against both the JS and Python call paths.
Op-type lists are from a 256 KB slice, so treat them as "these ops exist", not an exhaustive graph.

## 7d. Full file inventory (HF API tree, sizes in bytes, 2026-11-15)

### `bekko-embedding-v1-a8m` — 33 files

```
config.json                        1207    | README.md                      37112
modules.json                        229    | cli_args.json                  20418
1_Pooling/config.json               312    | eval_result.json               13884
config_sentence_transformers.json   289    | sentence_bert_config.json         55
special_tokens_map.json            1051    | tokenizer.json              34363442
tokenizer_config.json             46634    | .gitattributes                  1570
model.safetensors             211952896    <- BF16 (105,975,168 x 2 + hdr)
onnx/model.onnx               130099079    <- DEFAULT, 124 MiB
onnx/model_fp16_not_default.onnx        227378629
onnx/model_fp32_not_recommended.onnx    423986463
onnx/model_O1_fp32_not_recommended.onnx 423972584
onnx/model_O2_fp32_not_recommended.onnx 423968906
onnx/model_O3_fp32_not_recommended.onnx 423968864
onnx/model_qint8_avx512_not_recommended.onnx  106218852
onnx/model_qint8_arm64_not_recommended.onnx   106218852
onnx/model_quint8_avx2_not_recommended.onnx   106235748
openvino/openvino_model.bin             130013028  (+ .xml 176731)
openvino/openvino_model_fp16_not_default.bin   211950624 (+ .xml 191275)
openvino/openvino_model_fp32_not_recommended.bin 423901028 (+ .xml 173949)
openvino/openvino_model_qint8_not_recommended.bin 107114536 (+ .xml 263500)
```

### `bekko-embedding-v1-a25m` — 25 files

Same layout minus `cli_args.json` / `eval_result.json`; PLUS an `openvino_model_qint8_not_recommended`
pair **is absent** here (a8m has it, a25m's tree list shows only default/fp16/fp32). Sizes:
`model.safetensors` 492,945,504 (F32 = 123,234,432 x 4); `onnx/model.onnx` 199,300,251 (190 MiB);
fp16 296,579,802; fp32 ~493,1xx,xxx; qint8/quint8 123,979,898 / 124,034,810;
openvino default .bin 199,050,084 (+ .xml 489,025). `tokenizer.json` identical 34,363,442.

### `bekko-static-embedding-v1` — 58 files, different layout

```
config_sentence_transformers.json     283   model.safetensors           409600096  <- FP16 (200M x 2)
modules.json                          156   tokenizer.json                5104874
backend_config.json                   136   backend_manifest.json            6615
bekko_static_backend.py              8883   README.md                       22036
```
No `1_Pooling/`, no `sentence_bert_config.json`, no `config.json`, no `special_tokens_map.json`.
Twelve ONNX + twelve OpenVINO (dims x {fp16,int8}):

| dim | fp16 onnx | int8 onnx | fp16 ov.bin | int8 ov.bin |
|---|---|---|---|---|
| 1024 | 409,600,832 | 205,600,965 | 409,600,028 | 205,600,028 |
| 512 | 204,800,829 | 103,200,965 | 204,800,028 | 103,200,028 |
| 256 | 102,400,829 | 52,000,965 | 102,400,028 | 52,000,028 |
| 128 | 51,200,829 | 26,400,965 | 51,200,028 | 26,400,028 |
| 64 | 25,600,827 | 13,600,963 | 25,600,028 | 13,600,028 |
| 32 | 12,800,827 | 7,200,963 | 12,800,028 | 7,200,028 |

(Sizes = 200,000 x dim x {2,1} + ~800 KB overhead → confirms int8 = the table only.)
`training_scripts/`: `train_model.py` 138,549 · `train_tokenizer.py` 16,096 · `export_fp16.py` 2,098 ·
`mnrl-full.yaml` 2,267 · `bekko-unsupervised-multilingual-40-direct.json` 47,608 · `README.md` 5,633.

### Sibling repos (whole `hotchpotch` bekko/hakari family)

`bekko-embedding-v1-a8m-pt`, `-a25m-pt` (pruned bases), `-a8m-GGUF`, `-a25m-GGUF`,
`bekko-static-embedding-v1`, `query-crafter-multilingual` (1.72B, Qwen3-1.7B base, 2025-11-15),
`query-crafter-japanese-Qwen3-{1.7B,4B}`, `bekko-system-one-v0-{17m,68m,400m}` (the reranker/System-1
line from the earlier sweep). GGUF repos: `{BF16,F16,Q8_0}.gguf` + `Modelfile` + `conversion.json`
(a8m BF16 217,988,000 / Q8_0 118,639,520). `bekko-embedding-web` is a **Space** (API returns 401 on
the models endpoint, which is expected).

## 7e. Tokenizer + stage-2 training config (read raw)

### Tokenizer (a8m `tokenizer_config.json` / `special_tokens_map.json`)

| special | id |
|---|---|
| `<pad>` | 0 |
| `<eos>` (= sep) | 1 |
| `<bos>` (= cls) | 2 |
| `<unk>` | 3 |
| `<mask>` | 4 |

`add_bos_token: true`; vocab 256,000 (`config.json`); `additional_special_tokens: [<start_of_turn>,
<end_of_turn>]` (Gemma-family leftovers from mmBERT's tokenizer). **Inconsistency in the release:**
`config.json` says `cls_token_id: 1` while `special_tokens_map.json` says `cls_token = <bos>` = 2 — the
config's token-id fields and the special-tokens map disagree; trust the map (`<bos>`=2) for actual
tokenization, but note it, because a caller building inputs from `config.json` ids would be off by one
on cls/sep.

### Stage-2 fine-tune — `cli_args.json` (a8m), verbatim fields

- `attn_implementation: flash_attention_2`, `bf16: true`, `batch_sampler: no_duplicates_fast`,
  `learning_rate: 1e-05`, `loss_mini_batch_size: 32` (GradCache), `eval_steps: 400`,
  `global_batch_size` per length-group map `{1152:128, 240:16, 288:32, 432:32, 480:64, 768:64, ...}`.
- **Losses** (identical for `doc_doc` and `query_doc` stacks):
  - `CachedMultipleNegativesMaskedBidirectionalRankingLoss` — τ 0.03, margin 0.01, `doc_doc` variant
    sets `include_doc_to_query_loss: true`;
  - `QuantizationAwareLoss` — `quantization_precisions: [float32, int8, ubinary]`,
    `quantization_weights: [1.0, 0.1, 0.1]`;
  - `MatryoshkaLoss` — dims `[384,256,128,64]`, weights `[1.0,0.3,0.15,0.1]`.
- **Config path leaks the lineage**: `.../a8m-ft-prefix-none-from-full-prefix-none-a25m-ftdata.yaml`
  — the a8m fine-tune ran on **a25m's fine-tune data config**, `prefix-none`, from the a8m pretrain
  checkpoint `mmBERT-L4H384-pruned/a8m-pretrain-full-unir-v9-prefix-none-mrl-qat/.../final`.
- **`data_summary`** — the real stage-2 mixture with row counts: `ruri_v3_ft-*` (nli 222,429;
  auto-wiki-qa-nemotron 154,956; jsquad 61,659; quiz-no-mori 37,437; jaquad 31,253; quiz-works 30,631;
  mkqa 30,310; miracl 25,905; jqara 19,515; mr-tydi 18,200); `bge_m3_ft-*` (msmarco 200,000;
  squad 87,599; hotpotqa 84,516; dureader 80,416; mmarco_chinese 80,000; mr-tydi 48,729; miracl 40,203;
  ATEC 11,325; BQ 12,518; LCQMC 10,000; PAWSX 9,900); `bekko_embedding_hard_negatives-*`
  (wikipedia_hard_negatives_english 250,000; additional-query-doc 80,000; extra-four 80,000;
  additional-doc-doc 40,000; long_docs_en 12,000; long_docs_{ar,de,es,fr,it,ja,ko,pt,ru,zh} 2,000 each).
- `eval_result.json` = per-task per-language MNanoBEIR nDCG@10 (e.g. NanoFEVER-en 0.872,
  NanoArguAna-en 0.548, NanoDBPedia-en 0.610), the raw artifact behind the card's aggregate.

## 8. Third sibling — `bekko-static-embedding-v1` (the static seat)

Same family, **different model class** — directly relevant to egr's static-filter stage:

| | value |
|---|---|
| Type | `StaticEmbedding` — token lookup + mean pooling, **0 transformer layers** |
| Params | 204,800,000 (200,000 × 1024 table; the whole model *is* the table) |
| Tokenizer | custom uncased WordPiece, 200k tokens (30k English core) |
| Output | 1024-dim, MRL → 512/256/128/64/32 |
| Languages | 40 target (en, ja, zh, ar, de, fr, es, hi, ko, …, no code target) |
| License / created | MIT / 2026-09-14 |
| Artifacts | per-dim × {fp16, int8} ONNX **and** OpenVINO; INT8 512-dim = **103.2 MB** |

**vs other static models (MNanoBEIR / MMTEB-Ret):**

| model | MNanoBEIR | MMTEB Ret | Note |
|---|---|---|---|
| **bekko-static 1024d** | **43.76** | **49.96** | 204.8M table |
| bekko-static 512d | 42.89 | — | 103.2 MB int8 |
| static-similarity-mrl-multilingual-v1 | 32.29 | 41.21 | |
| **potion-multilingual-128M** | **32.23** | **37.86** | 256d — the potion family |
| static-retrieval-mrl-en-v1 | – | – | English-only, NanoBEIR-en 50.35 |

bekko-static beats potion-multilingual by **~11 pts on MNanoBEIR**, ~12 pts on MMTEB Retrieval, and
higher on 36/37 HAKARI benchmark averages (NanoIndicQA the exception). Against contextual models it
is ~1 pt behind mE5-small on MMTEB Retrieval with zero transformer layers. Limits stated on card:
word order does not matter (bag of tokens); low absolute cosines; BitextMining/PairClassification
below static-similarity; BM25 stronger on long-doc retrieval.

## 9. Limitations (from cards + paper §8, verbatim intent)

- Bi-encoder, **not** a cross-encoder reranker — MMTEB Reranking here is bi-encoder similarity.
- HAKARI-Bench is author-maintained (self-citation) — always read with official MMTEB;
  central claims are cross-checked on MMTEB (independent).
- Not SOTA across all embedding categories — weak on Classification, Clustering, PairClassification;
  author says use another model for non-retrieval.
- Language quality uneven (worst: Thai/Arabic/Serbian); evaluate on target data.
- HAKARI Nano ranks reproduce official rankings at Spearman >0.97 (author's claim).
- Long-document dense retrieval is unsolved — **BM25 wins outright** on both long benchmarks.
- Dense long-doc: Bekko's own advice is "hybrid BM25 + dense, Bekko slots in cheaply as the dense
  component."

## 10. egr relevance (card data only — nothing here measured in egr)

- **Architectural edge over f2llm-80M is the G-L-L attention** (2/3 of layers local ±128 → no S²
  term), matching memory #3197. But note the author's own caveat: ModernBERT optimisation is
  GPU-kernel-oriented and may map *worse* onto CPU than a plain encoder — so on the 12400F the
  architecture argument is not guaranteed to convert into speed.
- **Deployment tax is the blocker, not quality.** egr links ORT statically; bekko's own guidance is
  "OpenVINO, not ORT" (5.5–6.1× claim). The ONNX artifact exists and is what egr would run — the
  *unmeasured* question is start to finish on ORT at egr's chunk shape on this box. Untested.
- **Vocab-table tax**: 98M of 106M params (a8m) / 123M (a25m) is the table; the compact artifact is
  124/190 MiB. Against egr's ~50M-comfortable seat budget (#3139) both exceed it on disk, though
  AP is small.
- **Retrieval seat, not judge seat** — no scoring head, bi-encoder only (confirmed by file listing:
  `ModernBertModel`, no sequence-classification).
- **The static sibling is the most directly relevant artifact here**: `bekko-static-embedding-v1`
  occupies egr's potion seat, and the card puts it ~11 pts above the potion family on MNanoBEIR —
  but at 204.8M table params (103.2 MB int8 at 512d) vs potion-code-16M (16 MB) and with **no code
  training target**, where egr's stage-1 sees mixed code+prose+logs. A prose-recall A/B, not an
  assumed win.

## 11. Verified discrepancies / notes

- a8m downloaded more but has *fewer* likes than a25m (5,704/31 vs 5,321/37) — both negligible.
- Metadata `downloads` on `bekko-static-embedding-v1` reads `0` while it has 22 likes and is the
  SOTA static model — treat the downloads field as unreliable for that repo.
- Two different `NanoCoIR` values appear across sources: card HAKARI table (a8m 0.747 / a25m 0.786)
  and the paper's Table 3 (a8m 0.747 / a25m 0.786) — consistent; the static card's separate table
  lists potion at 45.38 on the same benchmark, i.e. a different model set, not a conflict.
- a8m safetensors is BF16, a25m F32 — the two released repos are not the same storage dtype. Their
  `config.json` agree: `dtype: "bfloat16"` (a8m) vs `dtype: "float32"` (a25m).
- The static repo's `training_scripts/` is inside the *model* repo, not a separate GitHub project —
  consistent with the earlier finding that `bekko-embedding` has no standalone code repo (only
  `bekko-system-one` does).
- **a8m's `model.safetensors` size (211,952,896) = 105,975,168 x 2 + header**, and a25m's
  (492,945,504) = 123,234,432 x 4 + header — the file sizes *arithmetically confirm* the BF16/F32
  dtype split, not just the config strings.
- The default `onnx/model.onnx` sizes (a8m 130.1 MB, a25m 199.3 MB) match the cards' 124 / 190 MiB
  claims — so the card's "compact artifact" is the default ONNX, not a separate file.
- a8m's `config.json` is 1207 B but a25m's is 1685 B — the delta is a25m's explicit `layer_types`
  array + `rope_parameters` block (a8m uses only the periodic `global_attn_every_n_layers`).
