# hs-embed-1 — provenance and what the checkpoint actually says

`hindsight-ai/hs-embed-1`, fetched 2026-11-26 into `models/hs-embed-1/`
(gitignored). A fine-tune of `hotchpotch/bekko-embedding-v1-a25m`, which failed
our 2026-11-16 code gate (CoREB T2C nDCG .399 vs f2llm .445, rel2 recall .569 vs
.661).

## Artifacts (as downloaded from `resolve/main`)

| file | bytes | sha256 |
|---|---|---|
| `onnx/model.onnx` | 152,245,964 | `ad880bb19889113774d139ca02c20d4eeda936ebefb3e0d647492b20968ce432` |
| `tokenizer.json` | 34,363,286 | `f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a` |
| `config.json` | 1,636 | `2085fb758dee656c5081c0273b64b450c2b07c71178a5e9478eac322ce43b4c0` |
| `1_Pooling/config.json` | 297 | `bcba049ffc874982ba08f4f6f92d6fce2f0314c5d99e5db552df0e3bce1340ec` |
| `modules.json` | 230 | `0580fad756940809b1bc064ce1e7c1275c8b0dd80869562fe0abeb6f7059cb97` |
| `config_sentence_transformers.json` | 284 | `d5a76f9e9a8fed4c066ed9c2e71ba66494e629ea732f0bce4137f75d55ef4422` |
| `sentence_bert_config.json` | 55 | `23aa234ef6021d513cdf56947c07aaa6977000d85dcd1fd423f650b3382a39ca` |
| `tokenizer_config.json` | 613 | `57fe0be2dd693c002ded76d476e3e4f280f8756f7a9c130bc9d7c6005044dda8` |

The ONNX session reports one input pair (`input_ids`, `attention_mask`, both int64)
and one output, `last_hidden_state` `[batch, sequence, 384]` (float32).

## Read from the checkpoint, not the card

| claim in the card | what the files say |
|---|---|
| mean pooling | `1_Pooling/config.json`: `pooling_mode_mean_tokens: true`, every other pooling mode false. **Confirmed.** |
| no prompts | `config_sentence_transformers.json`: `prompts: {"query": "", "document": ""}`, `default_prompt_name: null`. **Confirmed** — ceremony is the identity function. |
| cosine | `similarity_fn_name: cosine`, and `modules.json` lists only `Transformer` + `Pooling` — **there is no `Normalize` module**, so the ONNX output is not unit length and we normalise ourselves. |
| 8192 context | `max_position_embeddings: 8192`, `sentence_bert_config.max_seq_length: 8192`. Real, but see the memory note below. |
| 13M active | `config.json`: 7 layers, hidden 384, 6 heads, intermediate 1152, `layer_types` G-L-L-G-L-L-G (3 global, 4 local ±128). Counting block params gives ~11.4M; plus norms and the final norm it is the card's ~13M. The 98M table is the 256,000 x 384 token embedding. |
| int8 ONNX for CPU | True of the vocabulary table only. 152 MB = ~98 MB int8 table + ~14M params of fp32 body. **The transformer body runs in fp32**, which is what the throughput numbers measure. |

## Two limits that shape the harness

- **2,048-token cap for CoREB.** It is the cap the f2llm comparator was measured
  with (`bench/bekko-embedding-v1/gate-results/bigate_lib.py`, `MAX_TOK = 2048`),
  so using anything else would compare unlike instruments. It also bounds one
  forward: at 8,192 tokens a single global layer's scores are
  6 heads x 8192^2 x 4 B = 1.6 GB, before softmax's twin buffer.
- **Attention budget `rows x max_len^2 <= 1e6`** (egr's rule) with batches sorted
  by length. At CoREB doc lengths (mean 775 tokens, p95 1,822, max 3,188) that
  means 1-4 rows per forward; batching barely helps and the per-doc cost is a
  single-row forward. Page the corpus (192 docs/page) and keep the 2,048 cap: the
  first attempt held all 1,744 token lists and ran to a 3,188-token doc and peaked
  at 1,170 MB; paged with the cap it peaks at **768 MB**, and the spike is one
  long document's forward rather than accumulation.
