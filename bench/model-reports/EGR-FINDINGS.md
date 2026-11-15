# egr — model survey findings that affect the project

Scope: what the 2026-11 reranker/embedder sweep changes for egr as a
general-purpose, agentic information retriever (quick + indexed modes; media later).
Filter: only findings that change a decision, a measurement, or a design constraint.
Everything else (card trivia, resolved models) is deliberately absent.

---

## 1. Judge seat (quick's stage-2 reranker) — SETTLED, then re-opened

**Verdict: ettin-reranker-17m keeps the seat.** Nothing in the 2026 field displaced it.

Structural finding — **the small cross-encoder class is frozen**:
- bge-reranker (2023), mxbai-rerank-v1 (2024-02), ms-marco-MiniLM (2021), jina-reranker-v1-turbo (2024-04)
- ettin family (2026-05) is the **newest** model in the 17–40M band
- all 2025–26 reranker activity moved to **0.6B–8B decoder-LLM rerankers** (Qwen3-Reranker, Nemotron, zerank-2) — outside egr's budget by 6–40×

**Only 3 candidates survive every filter** (≤150M · permissive · cross-encoder):

| Model | Params | Same-axis MTEB(eng,v2) | CPU pps | Status |
|---|---:|---:|---:|---|
| ettin-32m | 32.8M | 0.5779 (+0.020) | 92.5 | in-family upgrade, int8 ONNX exists |
| ettin-68m | 68.6M | 0.5915 (+0.034) | 31.2 | only if 8.6× CPU is affordable |
| hs-rerank-1 | 114M / 15M act | est. ≈0.574 (bridged) | — | only outsider; MIT; int8 ONNX; **no same-axis score** |

**Eliminated by domination, not by budget:** `gte-reranker-modernbert-base`
(0.5843 @ 14.7 pps) is beaten by ettin-68m on *both* quality and speed.
That kills the "149M all-star" that card numbers (BEIR 56.19 / CoIR 79.99) made attractive.

**Unrankable (no retrieval benchmark anywhere):** MatterWaveAI `grt-30m-reranker`
— novel rotational arch (0 `nn.Linear`), but only AllNLI/STS-B, self-referential
table, fp32-only, custom remote code. The egr gate is its only possible evaluation.

---

## 2. The reranker's *window* matters more than the reranker

**The single most actionable finding, and it is not about model choice.**

A production RAG post-mortem (r/LocalLLaMA, 2026): a reranker made results *worse*
— Recall@1 fell 62.5 → 40.5, Recall@10 92.65 → 80.45. Two stacked mistakes:
1. used a **bi-encoder** (BGE-M3) as the reranker → re-derives the same cosine;
2. reranked **parent chunks that were too large** → the model "lost" the signal.

Fixing only the chunk size (rerank **child** chunks, not parents) turned it into
"crazy good" with the same class of model.

**Implication for egr:** `SLICE_WORDS = 110` (`src/quick/mod.rs`, ~150 tokens) is a
**first-class quality variable**, not a constant to leave alone. Two open questions:
- is 110 words optimal, or merely adequate?
- does slice *boundary* placement (head-of-chunk only today) discard the relevant
  sentence in long chunks?

This is testable in egr's own gate without any model swap: vary slice size/shape,
hold the reranker fixed, measure recall@k on the probe corpus.

---

## 3. Reranker gain is a property of the PAIR, not the reranker

From a 15-language translation-memory benchmark (all local, llama.cpp Q8_0):

| Embedder | Reranker | MRR | reranker Δ | R@20 |
|---|---|---:|---:|---:|
| F2LLM 4B | Zerank 2 4B | 0.919 | **+2.4%** | 98.4% |
| F2LLM 8B | Zerank 2 4B | 0.922 | +1.6% | 99.2% |
| BGE-M3 0.6B | BGE-M3 reranker | 0.821 | **−1.6%** | 91.9% |
| Qwen3-Embed 4B | Qwen3-Reranker 4B | 0.739 | +11.0% | 77.5% |
| Zembed 4B | Zerank 2 4B | 0.664 | **+25.8%** | 67.1% |
| Voyage 4 Large | Voyage Rerank 2.5 | 0.889 | +8.5% | 94.7% |

**Range: −1.6% to +25.8%.** A strong retriever barely benefits; a weak one benefits
enormously. So "is this reranker better" is unanswerable in isolation — it must be
measured **against egr's actual retriever (potion → slice → rerank)**, not on a card.

Also confirms the incumbent family is strong in the wild: **F2LLM 4B + Zerank 2 = 0.919
MRR locally**, beating the Voyage API pair. egr ships that family at 80M.

---

## 4. Cross-encoder vs everything else — the rule, reinforced

- **Bi-encoder cannot judge.** No joint q–d attention; re-scoring re-derives the
  retriever's own cosine. This is the f2llm-as-reranker mistake, independently
  rediscovered in the Reddit thread. Confirmed again for bekko (no scoring head —
  only `1_Pooling`, no `2_Dense`/sequence-classification).
- **Late-interaction cannot reliably judge either** — proven in egr's own probe
  (memory #3168): LateOn lost to ettin on the adversarial stratum (25/31 vs 32/37).
  Cause: unnormalized MaxSim is **length-monotonic**, so token-rich distractors win
  by accumulation (memory #3166).
- **The one late-interaction that fixes that flaw:** UIBK-Embedding-v1 —
  MaxSim + **0.75 × dense-cosine**, so short docs get an "about-ness" term.
  LongEmbed #1/214, zs100 clean. Worth a probe *as a retriever*, not as a judge.

---

## 5. Retrieval seat (indexed mode / potion slot)

**Incumbent f2llm-80M is unthreatened on code**, and its lead survives even
discounting contamination (CoIR .6838 @ zs50 — real but partly in-domain).

**The structural threat is architectural, not a score:**

| | f2llm-80M | ModernBERT-class (bekko, etc.) |
|---|---|---|
| Attention | **full global, all 8 layers** | local ±128 + global every 3rd |
| Attn grid per unit len² | 2048 | 384 |
| Cost scaling | **O(n²) everywhere** | **O(n) on 2/3 of layers** |

SPEC 5.3 already names **chunk length — not quantization — as f2llm's remaining
speed lever**, i.e. the quadratic term is the known bottleneck. ModernBERT-style
attention attacks exactly that term. This is the first mechanism-level answer to
"how would a challenger actually beat f2llm."

**But:** every ModernBERT candidate carries a deployment tax.

| Candidate | Real strength | Blocker |
|---|---|---|
| bekko-a8m / a25m | best quality-per-param (7.7M/24.9M active); zs100 on code+long; 100+ languages | wants **OpenVINO** (author: 5.5–6× ORT); egr ships ORT |
| UltraBERT-Embed-150M | best **clean** code (CoIR .7273 zs100) + English | **fp32 only, no ONNX**, `trust_remote_code`, ~576MB |
| mdbr-leaf-ir | **22MB int8 ONNX**, ORT-native | English-only, no code, **512 ctx** |
| code-embed-v2 | dense code | **CC-BY-NC — disqualified** |

**Untested question that decides bekko:** nobody has measured bekko **on ORT, in
egr, at egr's chunk shape**. SPEC 11.8 rejected OpenVINO *for f2llm* (int8: 1,702 vs
1,935 tok/s) — that verdict does not transfer to a different architecture.

---

## 6. Backend/runtime landscape

- **ORT is egr's shipped path** (static link). Any candidate whose fast path is
  OpenVINO / CoreML / vLLM / llama.cpp carries an integration cost against the
  single-binary constraint.
- **ONNX container ≠ fast on ORT.** bekko ships ONNX but documents ORT as slow
  *relative to OpenVINO on their box*.
- **`hs-rerank-1` is ORT-friendly** (ships int8 ONNX, card documents TEI serving) —
  a real point in its favour over bekko if both are ever gated.
- **Burn** (Rust ML framework with ORT support) is an open architectural question —
  not evaluated. Would trade the `ort` crate for a Rust-native path.

---

## 7. Zero-shot discipline — a reporting requirement, now enforced

**Never quote a score without its zs%.** Contamination is not uniform and it changes
conclusions:
- f2llm's code/English edge: **zs40–58** (partly trained-in)
- bekko's code/long/CodeRAG rows: **zs100** (clean)
- UIBK-Embedding BEIR #11: **zs26** — largely in-domain, *not* a clean result;
  its LongEmbed #1 and BRIGHT wins *are* zs100 clean

Rule: **100% = model never trained on any task in that benchmark**. A headline
number without zs% is not evidence.

---

## 8. Latency budget (community consensus, matches egr's design)

- **100–400 ms** is the ceiling practitioners accept for "find relevant chunks".
- egr's numbers sit inside that: warm search 6.7 ms; ettin rerank 0.65 s/28 slices —
  **at the edge**, which is why the seat is CPU-bound and why f2llm (2.42 s) lost it.
- "Don't go by reranking scores, go by what you can run fast on your hardware."
- Two independent reports: **8B ≈ 4B in practice** — the extra latency buys ~nothing.

---

## 9. Limitation worth documenting: similarity ≠ constraint

Embeddings and rerankers rank by *similarity*. They **cannot enforce hard
constraints** — "under $800", "modified after X", "not in this directory", "exclude
this type". A chunk matching every word of the query but violating a constraint still
ranks high.

**Relevance to agentic mode:** an agent that must honour explicit constraints needs
**structured filtering applied before/alongside the semantic path**, not hope that the
reranker sorts it out. If egr ever exposes agent-facing filters, this is the design
boundary to state, not discover.

---

## 10. Future media support — what this sweep does and doesn't cover

**Covered:** text only. Nothing in the survey addresses image/audio/video retrieval.

**Indirectly relevant mechanisms:**
- **Long context is solved on text** — UltraBERT 32k, MoEdern 32k (sliding ±256),
  UIBK 2048, GTE-ModernColBERT 8k. If media arrives via captions/transcripts, these
  are the length handles.
- **Vocab-table tax is the dominant fixed cost** in this size class (bekko: 98M of
  106M params; f2llm: 49M of 80M = 61%). Media encoders will add their own fixed
  heads — the "active vs total params" distinction (memory: bekko-a25m = 24.9M
  active / 123M total) is the right lens for budgeting.
- **No multimodal candidate was verified** (GRT-30M-Omni exists, unverified, no
  retrieval eval). Treat media as an open evaluation gap, not a solved problem.

---

## 11. Methodology rules earned the hard way this session

1. **Recency first, then scores.** `createdAt` before any comparison; a
   downloads-sorted search is a *lagging* indicator that systematically surfaces
   stale models. (Ranking jina-reranker-v1-turbo, 2024, as a "rival" was this bug.)
2. **One axis, or say "unplaceable".** Two scores from different benchmarks are not
   a comparison. Bridge estimates must be labelled as estimates with their error.
3. **Measure the pair, not the component.** Reranker value depends on the retriever;
   embedder value depends on the corpus.
4. **The gate is the only authority.** Card numbers rank candidates; only egr's
   `--json` path at egr's chunk shape ranks *models*. (Rules #3142/#3145.)
5. **A frozen field is a finding.** "Nothing newer exists in this size band" is a
   result worth recording — it stops the next person re-running the same search.

---

## Open actions (none started)

| # | Action | Why |
|---|---|---|
| 1 | Vary `SLICE_WORDS` + slice shape in egr's gate, reranker fixed | §2 — biggest untested lever, no model swap needed |
| 2 | Gate `ettin-32m` (int8 ONNX exists) vs 17m at 28-slice shape | §1 — only in-family upgrade with a real same-axis delta |
| 3 | Gate `hs-rerank-1` (ORT-native, MIT) | §1 — only outsider; settles the bridged ≈0.574 estimate |
| 4 | Measure bekko-a8m **on ORT** at egr chunk length | §5 — decides whether the OpenVINO detour is ever needed |
| 5 | Consider UIBK as a *retriever* (dense+MaxSim hybrid) | §4 — only late-interaction with the length-bias fix |
| 6 | Document the constraint-filter limitation for agentic mode | §9 — design boundary, not a bug |

---

*Sources: HF cards + file trees, official MTEB backend
(`mteb-leaderboard-backend.hf.space/v1`), the Ettin reranker blog (same-axis CPU
table), egr's SPEC.md/CLI.md, and r/LocalLLaMA production post-mortems. All card
numbers; nothing here has been measured in egr's own path.*
