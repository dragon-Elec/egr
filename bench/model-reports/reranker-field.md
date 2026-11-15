# Reranker field — same-axis ranking (MTEB(eng, v2) Retrieval)

Baseline axis: **MTEB(eng, v2) Retrieval, top-100 reranked, mean over 6 embedders**
(from the Ettin reranker blog, 2026-05-19). CPU throughput: **Intel i7-13700K,
SDPA** — the closest public number to egr's i5-12400F.

Incumbent seat: **ettin-17m** (17.6M, Apache-2.0, 2026-05-15).

## The table — one axis, real scores

| Reranker | Params | Type | MTEB(eng,v2) NDCG@10 | CPU pairs/s | Created | License |
|---|---:|---|---:|---:|---|---|
| Qwen3-Reranker-4B | 4.02B | decoder | 0.6367 | — | 2025-06 | Apache |
| mxbai-rerank-large-v2 | 1.54B | cross-enc | 0.6115 | incl. above | 2025-03 | Apache |
| **ettin-reranker-1b** | 1.00B | cross-enc | **0.6114** | 2.1 | 2026-05 | Apache |
| **ettin-reranker-400m** | 401M | cross-enc | **0.6091** | 5.2 | 2026-05 | Apache |
| **ettin-reranker-150m** | 151M | cross-enc | **0.5994** | 14.0 | 2026-05 | Apache |
| Qwen3-Reranker-0.6B | 596M | decoder | 0.5940 | — | 2025-05 | Apache |
| mxbai-rerank-base-v2 | 494M | cross-enc | 0.5920 | 3.5 | 2025-03 | Apache |
| **ettin-reranker-68m** | 68.6M | cross-enc | **0.5915** | **31.2** | 2026-05 | Apache |
| jina-reranker-m0 | 2.44B | decoder | 0.5856 | — | 2025-03 | CC-BY-NC |
| gte-reranker-modernbert-base | 150M | cross-enc | 0.5843 | **14.7** | 2025-01 | Apache |
| **ettin-reranker-32m** | 32.8M | cross-enc | **0.5779** | **92.5** | 2026-05 | Apache |
| granite-reranker-english-r2 | 150M | cross-enc | 0.5656 | 14.5 | 2025-08 | Apache |
| **ettin-reranker-17m** ← seat | 17.6M | cross-enc | **0.5576** | **267.4** | 2026-05 | Apache |
| bge-reranker-v2-m3 | 568M | cross-enc | 0.5526 | 6.0 | 2024-03 | MIT |
| zerank-2-reranker | 4.02B | decoder | 0.5300 | — | 2025-11 | Apache |
| bge-reranker-large | 560M | cross-enc | 0.5098 | 6.2 | 2023-09 | MIT |
| ms-marco-MiniLM-L6-v2 | 22.7M | cross-enc | 0.5082 | 143.9 | 2021 | Apache |
| ms-marco-MiniLM-L12-v2 | 33.4M | cross-enc | 0.5066 | 75.9 | 2021 | Apache |
| mxbai-rerank-large-v1 | 435M | cross-enc | 0.5063 | 4.3 | 2024-02 | Apache |
| ms-marco-MiniLM-L4-v2 | 19.2M | cross-enc | 0.4979 | 206.2 | 2021 | Apache |
| mxbai-rerank-xsmall-v1 | 70.8M | cross-enc | 0.4968 | 38.9 | 2024-02 | Apache |
| bge-reranker-base | 278M | cross-enc | 0.4890 | 19.2 | 2023-09 | MIT |
| mxbai-rerank-base-v1 | 184M | cross-enc | 0.4865 | 13.4 | 2024-02 | Apache |

**jina-reranker-v1-turbo-en is absent from this benchmark** — I cannot place it. That
was the error: called a "rival" on shape + downloads with no same-axis score.

## Ranked candidates for egr's seat (quality @ CPU-latency)

| Rank | Model | Params | MTEB | CPU pairs/s | vs ettin-17m | Verdict |
|---:|---|---:|---:|---:|---|---|
| — | **ettin-17m (incumbent)** | 17.6M | 0.5576 | **267.4** | — | seat |
| 1 | **ettin-32m** | 32.8M | 0.5779 | 92.5 | +0.020, 2.9× slower | **best upgrade path** |
| 2 | **ettin-68m** | 68.6M | 0.5915 | 31.2 | +0.034, 8.6× slower | if budget allows ~70M |
| 3 | ettin-150m | 151M | 0.5994 | 14.0 | +0.042, 19× slower | over budget |
| ❌ | gte-reranker-modernbert-base | 150M | 0.5843 | 14.7 | +0.027, **18× slower** | **dominated by ettin-68m** |

## The domination result

**gte-reranker-modernbert-base is dominated by ettin-68m:**
- Quality: ettin-68m **0.5915** > gte **0.5843**
- Speed: ettin-68m **31.2** pairs/s vs gte **14.7** → **2.1× faster**
- Size: comparable; both Apache-2.0.

Same axis, better on both quality *and* CPU speed. gte-modernbert is out — not on
budget, on domination.

## What the numbers say

1. **The ettin family IS the frontier of this class.** It sweeps quality-per-param:
   17m (0.5576) beats 278M bge-base (0.4890); 32m (0.5779) beats 568M bge-v2-m3
   (0.5526); 68m (0.5915) ≈ 596M Qwen3-0.6B (0.5940); 1b (0.6114) ≈ 1.54B teacher.
2. **The upgrade path is inside the family, not outside it** — ettin-32m is the
   real candidate (+0.020 for 2.9× CPU cost).
3. **Every 2025–2026 challenger is either bigger (Qwen 0.6–4B decoders), dominated
   (gte), or non-commercial (jina-v3/m0 CC-BY-NC).**
4. **CPU is the binding constraint, not quality.** gte-modernbert at 14.7 pairs/s →
   28 candidates ≈ 1.9s: f2llm territory. ettin-17m at 267 pairs/s → 0.10s theoretical
   (0.65s measured with overhead). The 18× gap is why the seat is CPU-bound.

## Caveats

- Axis is **MTEB(eng, v2) Retrieval** — English web/prose. egr's corpus is
  code+prose+logs; no card measures that (memory #3134). Ranks are directional.
- CPU numbers are i7-13700K, not the 12400F; ratio is the transferable part.
- Benchmark measures reranking **top-100**; egr reranks ~28. Same shape, smaller K.
- None of the challengers has been run through egr's `--json` gate (rule #3142).

---
*Source: HF Ettin reranker blog (2026-05-19) — full MTEB(eng,v2) + CPU throughput
tables — plus control-card dates/licenses.*

---

## Explorer sweep — 2026-06+ cross-encoder class (recency-first, axis-labeled)

Discovery: HF API sorted by `createdAt` (reranker / cross-encoder / rerank /
`filter=text-ranking`), kept ≥2025-06-01, permissive licenses only. Downloads never
used to order. **Verified independently: hs-rerank-1 card + file tree.**

| Model | Created | Params | Arch | Ctx | License | ONNX/int8 | Benchmark (axis) | Fits? |
|---|---|---:|---|---:|---|---|---|---|
| **hindsight-ai/hs-rerank-1** | 2026-10-28 | 114M tot / **15M act** | cross-enc (mmBERT) | 8192 | **MIT** | **yes 153MB int8-table** | NanoBEIR 0.713 / BRIGHT 0.151 / MIRACL 0.577 | **new challenger** |
| MatterWaveAI/grt-30m-reranker | 2026-11-03 | 29.8M | rotational GRT (0 linear) | ? | Apache | no | AllNLI/STS-B **self-eval only** | fits, unproven |
| nlpai-lab/KURE-Reranker-nano | 2026-09-09 | 149.3M | cross-enc | 8192 | Apache | yes | **MLDR 79.66** + MTEB-ko 87.57 | over budget |
| Horizon-Labs/multilingual-reranker-small | 2026-10-01 | 140.6M | cross-enc | ? | Apache | GGUF/LiteRT | MIRACL mean 0.847 | over budget |
| Yuanbao-Reranker-0.6B | 2026-11-06 | 0.6B | **decoder** | 8192 | Apache | no | **MTEB-Code 78.44** / BEIR 61.30 | decoder, out |
| faxenoff/code-daemon-reranker-v1 | 2026-08-03 | ~117M | cross-enc (XLM-R) | ? | MIT | — | own pipeline only | no public bench |

### Explorer's four conclusions

1. **Code reranking in ≤100M is still empty** — confirms memory #3134. Only real code
table found is Yuanbao's MTEB-Code panel, all **≥0.27B or decoders** (Yuanbao-0.6B
78.44 > Qwen3-0.6B 73.03 > mxbai-base-v2 68.01 > bge-v2-m3 41.34). No ≤100M
cross-encoder has a published code score.
2. **Long-context:** only KURE-nano (MLDR 79.66) and Yuanbao (68.94) publish long-doc
numbers — **both over budget**. No cross-encoder anywhere reports LoCo/LongEmbed.
3. **hs-rerank-1 is the one genuine new entrant** — beats gte-modernbert on NanoBEIR
(0.713 vs 0.710) at 15M active, MIT, int8 ONNX. **No same-axis MTEB(eng,v2) score**;
bridging via 4 shared models (gte +0.126, mxbai-xsmall +0.132, L12 +0.151, L6 +0.146)
estimates **≈0.574 ± 0.013** — *estimate only*, still below ettin-32m (0.5779).
4. **ONNX/int8 gap for the seat is now closed** — community exports exist for
ettin-17m (bpmatt, 2026-11-14) and ettin-32m int8 (DheerLabs, 2026-11-06).

**Net:** 2026's 17–100M class is not empty but **nothing beats the Ettin family
on-axis**. `hs-rerank-1` is the only candidate worth an egr-gate probe — and its
estimated 0.574 lands *between* ettin-17m (0.5576) and ettin-32m (0.5779).
