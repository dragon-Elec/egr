# Reranker candidates — compiled list (with pages)

Seat: egr `quick` judge. Cross-encoder (joint q–d attention), **≤150M params**,
permissive license, CPU (i5-12400F). Incumbent: `cross-encoder/ettin-reranker-17m-v1`.

Baseline axis: **MTEB(eng,v2) Retrieval, top-100 reranked** (Ettin blog, 2026-05-19).
CPU pairs/s = i7-13700K SDPA. All numbers are cards, not egr's path.

---

## The 6 to measure

### 1. ettin-reranker-32m ⭐
https://huggingface.co/cross-encoder/ettin-reranker-32m-v1
32.8M · ModernBERT 10L/384 · 8k · Apache · 2026-05-15 · MTEB **0.5779** (+0.020) · 92.5 pps
int8 ONNX export exists (DheerLabs). Best in-family upgrade; same recipe, zero shift.

### 2. ettin-reranker-68m
https://huggingface.co/cross-encoder/ettin-reranker-68m-v1
68.6M · ModernBERT 19L/512 · 8k · Apache · MTEB **0.5915** (+0.034) · 31.2 pps
Best same-axis fit; 8.6× CPU cost is the open question.

### 3. hindsight-ai/hs-rerank-1 ⭐
https://huggingface.co/hindsight-ai/hs-rerank-1
114M / **15M active** · mmBERT · 8k · MIT · 2026-10-28 · NanoBEIR **0.713** ·
est. MTEB **≈0.574** (bridged ±0.013) · int8 ONNX 153MB
Only real outsider; newest; beats gte on NanoBEIR. No same-axis score.
(1.28M dl / 6 likes — inflated ratio, ignored since we don't rank by downloads.)

### 4. nlpai-lab/KURE-Reranker-nano
https://huggingface.co/nlpai-lab/KURE-Reranker-nano
149.3M · A.X-Encoder-base · 8k · Apache · 2026-09-09 · **MLDR 79.66** · MTEB-ko 87.57
Korean+English. Only ≤150M model with a long-document reranking number. No ONNX.

### 5. Horizon-Labs/multilingual-reranker-small
https://huggingface.co/Horizon-Labs/multilingual-reranker-small
141M · mmBERT-small · Apache · 2026-10-01 · mean **0.847** (MIRACL 0.779 / Wiki 0.969 / other 0.793)
40+ languages, distilled from Qwen3-Reranker-4B, int8 ONNX 256MB (Δ0.001 fp32). MIRACL column in-domain.

### 6. MatterWaveAI/grt-30m-reranker 🔶
https://huggingface.co/MatterWaveAI/grt-30m-reranker
29.3M · GRTForSequenceClassification — 12 Givens/Clifford blocks, **0 nn.Linear** · Apache · 2026-11-03
**No retrieval benchmark** (only AllNLI/STS-B, self-referential). fp32 only, remote code, ROCm-benched.
The only candidate no card can rank — the egr gate is its sole evaluation.

### 7. ettin-reranker-150m — borderline
https://huggingface.co/cross-encoder/ettin-reranker-150m-v1
150.9M (0.9M over) · MTEB **0.5994** (+0.042) · 14.0 pps. Include only if the 150 cap has slack.

---

## Resolved — no probe needed

**Below seat (MTEB < 0.5576):** ms-marco MiniLM L4/L6/L12 (0.4979–0.5082, 2021, 512 ctx) ·
mxbai-rerank xsmall/base/large-v1 (0.4865–0.5063, 512 ctx) · bge-reranker-base (0.4890).
**Dominated:** gte-reranker-modernbert-base (0.5843 — ettin-68m beats it on quality *and* 2.1× speed).
**Non-commercial (CC-BY-NC):** jina-reranker v3 / v3.5 / m0 / v2-multilingual.
**Unplaceable:** jina-reranker-v1-turbo-en (2024; no same-axis score) · code-daemon-reranker-v1 (own eval only).

---

## Reference — same-axis field (MTEB(eng,v2))

| Reranker | Params | MTEB | CPU pps |
|---|---:|---:|---:|
| Qwen3-Reranker-4B | 4.02B | 0.6367 | — |
| mxbai-rerank-large-v2 | 1.54B | 0.6115 | — |
| ettin-reranker-1b | 1.00B | 0.6114 | 2.1 |
| ettin-reranker-400m | 401M | 0.6091 | 5.2 |
| ettin-reranker-150m | 151M | 0.5994 | 14.0 |
| Qwen3-Reranker-0.6B | 596M | 0.5940 | — |
| mxbai-rerank-base-v2 | 494M | 0.5920 | 3.5 |
| ettin-reranker-68m | 68.6M | 0.5915 | 31.2 |
| jina-reranker-m0 | 2.44B | 0.5856 | — |
| gte-reranker-modernbert-base | 150M | 0.5843 | 14.7 |
| ettin-reranker-32m | 32.8M | 0.5779 | 92.5 |
| granite-reranker-english-r2 | 150M | 0.5656 | 14.5 |
| **ettin-reranker-17m ← SEAT** | 17.6M | 0.5576 | 267.4 |
| bge-reranker-v2-m3 | 568M | 0.5526 | 6.0 |
| zerank-2-reranker | 4.02B | 0.5300 | — |
| bge-reranker-large | 560M | 0.5098 | 6.2 |
| ms-marco-MiniLM-L6-v2 | 22.7M | 0.5082 | 143.9 |
| ms-marco-MiniLM-L12-v2 | 33.4M | 0.5066 | 75.9 |
| mxbai-rerank-large-v1 | 435M | 0.5063 | 4.3 |
| ms-marco-MiniLM-L4-v2 | 19.2M | 0.4979 | 206.2 |
| mxbai-rerank-xsmall-v1 | 70.8M | 0.4968 | 38.9 |
| bge-reranker-base | 278M | 0.4890 | 19.2 |
| mxbai-rerank-base-v1 | 184M | 0.4865 | 13.4 |

*Source: HF Ettin reranker blog (2026-05-19). None measured in egr's path — the gate (rule #3142) is the authority.*
