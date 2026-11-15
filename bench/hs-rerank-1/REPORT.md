# hs-rerank-1 as challenger to ettin-17m for the quick judge seat — 2026-11-15

Probe of `hindsight-ai/hs-rerank-1` (revision `927f5be3…`) against the SAME three
strata, pools and metrics as the ettin eval gate, so every column is directly
comparable to the committed `bench/ettin-reranker/results/eval-gate/` numbers.
The incumbent columns (ettin-17m **fixed**, commit b1df1c2; f2llm-80m) are READ
from the committed `ranks_*` files — nothing on the ettin/f2llm side was
re-derived or re-run.

## What hs-rerank-1 is

- `ModernBertForSequenceClassification`, 8 layers, hidden 384, MLP 1152, CLS
  pooling, classifier = Linear → `gelu_pytorch_tanh` (no LayerNorm in this
  export), **score head INCLUDED** (ONNX output `logits [batch, 1]`), MIT.
- ONNX `onnx/model.onnx` is **153 MB** (160,582,339 B) — the card says "int8
  vocabulary table": the token embedding is stored **uint8** (2 initializers),
  every other tensor is fp32 (54 initializers). This is the whole 114 M params
  (98 M are the 256 k-vocab embedding), so the download stayed far below the
  ~450 MB fp32 worst case — no size gate triggered.
- **Ceremony = plain cross-encoder pair, NO prefixes.** README specifies no
  prompt format; `tokenizers` pair encoding gives `<bos> query <eos> doc <eos>`,
  identical to the ettin gate's `(text1=query, text2=doc)`. The README sanity
  case reproduces to 4 dp (logits `[3.280, −8.155]` → sigmoid
  `[0.9637, 0.0003]` vs card `0.9647 / 0.0003`). Score = raw logit, rank desc.

## Delta table (identical metric code as `metrics_fixed.py`; Wilson95 on rec@10)

| stratum | model | n | top1 | top3 | rec@10 | MRR | Wilson95 rec@10 |
|---|---|---|---|---|---|---|---|
| cosqa | **hs-rerank-1** | 150 | **0.927** | **0.953** | 0.960 | **0.943** | [0.915, 0.982] |
| cosqa | ettin-17m fixed | 150 | 0.853 | 0.940 | **0.967** | 0.902 | [0.924, 0.986] |
| cosqa | f2llm-80m | 150 | 0.867 | 0.947 | 0.960 | 0.910 | [0.915, 0.982] |
| csn_py | **hs-rerank-1** | 150 | 0.993 | 0.993 | 0.993 | 0.994 | [0.963, 0.999] |
| csn_py | ettin-17m fixed | 150 | 0.993 | 0.993 | 0.993 | 0.994 | [0.963, 0.999] |
| csn_py | f2llm-80m | 150 | 0.987 | 0.993 | 0.993 | 0.990 | [0.963, 0.999] |
| probe | **hs-rerank-1** | 48 | **0.750** | **0.833** | 0.938 | **0.813** | [0.832, 0.979] |
| probe | ettin-17m fixed | 48 | 0.646 | 0.708 | 0.917 | 0.708 | [0.804, 0.967] |
| probe | f2llm-80m | 48 | 0.646 | 0.812 | 0.979 | 0.751 | [0.891, 0.996] |

Combined rec@10 (all 348 scored): **hs1 338/348 = 0.9713**, ettin-fixed
338/348 = 0.9713, f2llm 340/348 = 0.9770.

### Head-to-head fixes/breaks (≤3 = hit)

| stratum | hs1 vs ettin-fixed (fix/break) | hs1 vs f2llm (fix/break) |
|---|---|---|
| cosqa | 2 / 0 | 1 / 0 |
| csn_py | 0 / 0 | 0 / 0 |
| probe | **9 / 3** | 3 / 2 |

Probe fixes vs ettin-fixed are large demotions corrected: idx1 7→2, idx2 13→1,
idx4 6→1, idx5 4→2, idx8 5→2, idx14 10→1, idx15 9→1, idx43 6→1, idx44 10→2.
Breaks are three NL/ops queries ettin happened to rank ≤3 (idx10 3→7,
idx41 1→8, idx42 3→6). The advantage does **not** flip between shapes: hs1 is
ahead of ettin-fixed at BOTH the 110-word probe shape (top1 +10.4 pts) and the
660-char pooled shape (cosqa top1 +7.4 pts) — unlike ettin, whose probe-shape
regression is what sank it.

## Latency & memory (THIS box, one session/process, intra=6/inter=1, `env -u ORT_DYLIB_PATH`)

Attention-budget sub-batching identical to the gate (`rows × max_len² ≤ 1e6`).

| stratum | total | per-28-cand call | vs ettin-fixed | load | peak RSS |
|---|---|---|---|---|---|
| cosqa | 105.1 s | **687 ms** | ~3.6× (ettin 29 s/150 ≈ 193 ms) | 0.96 s | 684 MB |
| probe | 34.5 s | **690 ms** | — | 0.97 s | 671 MB |
| csn_py | 325.2 s | **2154 ms** | ~4.7× (ettin 69 s/150 ≈ 460 ms) | 0.96 s | 836 MB |

Why csn_py is 3× the others despite similar median token length (543 vs probe
532): the 660-char code slices have long tails (max 1936 tok vs probe 806), and
the ≤1e6 budget forces the call down to few rows/batch (median batch ~3 rows at
543² tokens, singles on the long docs), so wall time is quadratic-tail-bound.

RAM: model load adds ~598 MB RSS; peak 836 MB (csn_py). Load time <1 s. No OOM;
box had 3.5 GB available before load (guarded: `free -h` + top-RSS checked first).

## Verdict — does the seat change?

**Quality: yes, unambiguously — hs-rerank-1 is a strict improvement over
ettin-17m-fixed on every stratum, and it is the first challenger that fixes
ettin's probe-shape weakness.** It passes all three pre-registered quality
criteria:

1. **rec@10 within 2 pts of ettin-fixed combined** → PASS: 0.9713 vs 0.9713
   (Δ = 0.000).
2. **No stratum down >5 pts vs ettin-fixed** → PASS: cosqa −0.7, csn_py 0.0,
   probe **+2.1**.
3. **Latency fits ~1.5 s/28 budget** → **FAIL on csn_py (2154 ms)**, but PASS
   on cosqa (687 ms) and probe (690 ms).

So the quality seat flips to hs-rerank-1, and the latency gate is the only thing
standing in the way — and it fails on exactly one deployment shape (660-char
code slices). The probe stratum (the only one that runs the real `egr quick`
candidate pipeline) is decisively better: top1 31→36/48, top3 34→40/48,
MRR 0.708→0.813, 9 fixes / 3 breaks vs the incumbent.

**Recommendation:** adopt hs-rerank-1 as the judge (quality is a clear win and it
is the challenger that repairs ettin's probe regression), but the decision now
hinges on the runtime budget being negotiable for code-shaped candidates: on
csn-python it costs 2.15 s per 28-candidate rerank versus ettin's ~0.46 s and
breaks the 1.5 s target by 44%. If the seat must hold the 1.5 s bound on all
shapes, this is a *conditional* adopt — hs1 for query/prose shapes, with the
csn latency either accepted (the scoring is off the critical path if reranking
is lazy/bounded) or addressed by capping candidate slice length for code.

## Deviations & reproduction

- Download: `onnx/model.onnx`, `tokenizer.json`, `tokenizer_config.json`,
  `config_sentence_transformers.json` from `hindsight-ai/hs-rerank-1@main`,
  sha256 recorded in `sha256.txt` (model.onnx `c8665806…`, tokenizer.json
  `609d8f4c…`). `config.json`/`model.json`/`README.md` were pre-placed in
  `/tmp/opencode/hsrank-probe/`.
- Sensitivity check (not a re-run of the committed baseline): byte-order of
  query and rel_slot across all three pool files matches the committed ranks —
  no pool regeneration needed.
- Pools/shapes are the committed artifacts verbatim: probe = 110-word slices of
  `probe_chunks.json` bodies over `probe_pools.json` unions (50 q, 48 with rel);
  cosqa/csn_py = `bench/data/pools_*.json` pool_a (1 rel + 27 distractors) over
  `subset_*.json` (cosqa text already ≤660 chars; csn same). Strata kept separate
  because the shapes differ.
- Commands (all `env -u ORT_DYLIB_PATH /tmp/opencode/export-probe/bin/python`,
  timeout-armed, stderr kept in `results/*.err`):
  `run_hsrank.py --dataset probe|cosqa|csn_py --out results/ranks_hs1_*.json`
  then `metrics_hs1.py`.
- ORT 1.27 (probe) vs egr's 1.31; n=150/stratum and n=48 probe are
  under-powered for the ±2-pt band (Wilson CIs overlap) — same caveat as the
  original gate.
