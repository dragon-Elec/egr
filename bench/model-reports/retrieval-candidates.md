# Retrieval candidates — compiled list (with pages)

Not the judge seat — these are **retrievers** (stage-1 / embedding). Bi-encoder =
one vector per text, cosine. Late-interaction = one vector per token, MaxSim.
Incumbent: `codefuse-ai/F2LLM-v2-80M` (egr default, shipped int8).

Axes: **MTEB(eng,v2)** seniority · **CoIR** (code) · **LongEmbed** (long-context) ·
**BEIR**. Card numbers, not egr's path.

---

## Bi-encoders

### 1. bekko-embedding-v1-a8m ⭐
https://huggingface.co/hotchpotch/bekko-embedding-v1-a8m
7.7M active / 106M total · ModernBERT 4L/384 · 384-dim (MRL→256/128/64) · **8k** · **MIT** · 2026-07-07
CoIR **0.5424** (zs100) · LongEmbed **0.7060** (zs100) · MTEB(eng,v2) 0.6080 · CodeRAG 0.5571
Best quality-per-param found. 100+ languages. Wants **OpenVINO on CPU** (author: 5.5–6× over ORT).

### 2. bekko-embedding-v1-a25m ⭐
https://huggingface.co/hotchpotch/bekko-embedding-v1-a25m
24.9M active / 123M total · ModernBERT 13L/384 · same surface · **MIT** · 2026-07-19
CoIR **0.5837** (zs100) · LongEmbed **0.7319** (zs100) · MTEB(eng,v2) 0.6225 · CodeRAG **0.6208**
Quality pick of the pair; ~2.7× less CPU than a8m.

### 3. UltraBERT-Embed-150M
https://huggingface.co/dmis-lab/UltraBERT-Embed-150M
113M active / 151M total · UltraBERT 24L/768 · 768-dim · **32k** · Apache · 2026-10-10
CoIR **0.7273** (zs100) · MTEB(Code) 0.7330 (zs100) · LongEmbed 0.7930 (zs100) · MTEB(eng,v2) 0.6724 (zs95)
Best **clean** code + best English. fp32-only, no ONNX, needs remote code.

### 4. mdbr-leaf-ir
https://huggingface.co/MongoDB/mdbr-leaf-ir
23M / 11M active · BERT 6L/384 · 768-dim · **512 ctx** · Apache · 2025-08-08
**BEIR 0.5355** (zs80) · MTEB(eng,v1) rank 286/356
Smallest deployable: int8 ONNX **22MB**, ORT-native. English, no code, 512 cap.

### 5. mdbr-leaf-mt
https://huggingface.co/MongoDB/mdbr-leaf-mt
23M / 11M active · BERT 6L/384 · 1024-dim · **512 ctx** · Apache · 2025-08-12
**MTEB(eng,v2) 0.6397** (zs100) · NanoBEIR 0.6215
Classification/STS/clustering pick; BEIR 0.4973. Same 512-cap limit.

### 6. code-embed-v2 — license out
https://huggingface.co/divakantpandey/code-embed-v2
92M active / 131M · RoBERTa 12L/768 · 1536-dim (MRL) · 1024 ctx (MTEB) · **CC-BY-NC-4.0** · 2026-10-19
CoIR 0.5343 · MTEB(Code) 0.5475. **Non-commercial — out for shipped tools.**

---

## Late-interaction (ColBERT-style, MaxSim)

### 7. UIBK-Embedding-v1
https://huggingface.co/DataScience-UIBK/uibk-embedding-v1
140M active / 179M · ModernBERT 22L/768 · 128-dim/token · 2048 ctx · Apache · 2026-10-09
**LongEmbed 0.9153 (#1/214, zs100)** · BEIR 0.5979 (**zs26 ⚠ in-domain**) · BRIGHT 0.1949 (#1)
Hybrid: dense vector stored as 3 extra token vectors → MaxSim = token-MaxSim + 0.75×cosine.
Custom remote code; needs PyLate/PLAID.

### 8. GTE-ModernColBERT-v1
https://huggingface.co/lightonai/GTE-ModernColBERT-v1
110M active / 149M · ModernBERT 22L/768 · 128-dim/token · 8192 ctx · Apache · 2025-04-30
**LongEmbed 0.9058 (#3/214, zs100)** · BEIR 0.5475 (zs66)
Ships fp32 + **int8 ONNX 143MB**. MaxSim length-biased (memory #3166).

### 9. SauerkrautLM-MoEdernColBERT-27M
https://huggingface.co/VAGOsolutions/SauerkrautLM-MoEdernColBERT-27M
12.3M active / 27M · MoE 2L/640, hash embedding, 2-of-8 MoE · 128-dim/token · **32k** · Apache · 2026-10-17
**Not on MTEB** — all card numbers self-reported (German/legal/long-doc). Hash embedding kills the vocab table (2.45M vs 19.2M).
Unverifiable; interesting mechanism (sliding-window ±256).

---

## Incumbent (for reference)

**codefuse-ai/F2LLM-v2-80M** — https://huggingface.co/codefuse-ai/F2LLM-v2-80M
32M active / 80M · Qwen3-arch 8L/320 · 320-dim · 40k ctx · Apache · 2026-03-06
CoIR **0.6838** (zs50) · MTEB(Code) 0.6797 (zs58) · CodeRAG 0.5646 · LongEmbed 0.3171 · MTEB(eng,v2) 0.6455 (zs43)
Shipped as 77MB int8 ONNX, **1,935 tok/s** bucketed (SPEC 5.3). Owns raw code; weak long-context; several code numbers partly in-domain (zs 43–58).

---

## Summary

| Role | Best pick | Why |
|---|---|---|
| quality-per-param | **bekko-a8m** | 7.7M active, clean across code+long+multilingual |
| quality | **UltraBERT-Embed-150M** | best clean code + English, but fp32-only |
| smallest drop-in | **mdbr-leaf-ir** | 22MB int8, ORT-native, English-only |
| long-context retrieval | **UIBK-Embedding** / **GTE-ModernColBERT** | LongEmbed #1/#3, both zs100 |
| code retrieval (incumbent) | **F2LLM-v2-80M** | still owns CoIR; partly in-domain |

*None measured in egr's path. Incumbent F2LLM is the only one shipped and measured.
Retrieval and judge are separate seats — a bi-encoder cannot judge (memory #3132).*
