# LateOn-Code-edge probe — final report

**Date:** 2026-11-14 · **Run by:** dispatcher inline (no lane) · **Verdict: SPLIT — ettin-17m keeps the judge seat; f2llm-80m keeps the index slot.**

## Why tested

Last credible untested judge challenger: 17M code-tuned late-interaction model (lightonai), built on the same ModernBERT backbone as ettin-17m, 66.64 MTEB Code v1, Apache-2.0, the default engine inside ColGREP. The "no ONNX" blocker was false — the repo ships an official ONNX (68 MB fp32) with the ColBERT projection fused (output 48-d/token). sha256(model.onnx) = ac5a92a685512b163c3c591438f518379309d2a98c4818a9c6e2986f789dc8ef.

Ceremony: `[Q]`/`[D]` prefix + lowercase, query len 256, doc len 2048, L2-normalized 48-d per token, MaxSim. Raw and query-normalized MaxSim produced identical rankings on the gate pools (no length bias on these strata, unlike Reason-32m).

## Results (gate pools verbatim)

| stratum | LateOn fp32 | ettin-17m ref | verdict |
|---|---|---|---|
| cosqa n=150 | top1 142 (.947) top3 143 (.953) r10 144 (.960) MRR .9528 | .840 / .940 / .967 / .894 | **LateOn big** (top1 +7pts, MRR +5.9pts; ettin r10 +1) |
| csn-python n=150 | r10 149 (.993) MRR .9936 | .993 / .994 | tie |
| probe stratum n=49 | top1 25 top3 31 r10 45 MRR .6148 | top1 32 top3 37 MRR .739 | **ettin decisively** — paired h2h: ettin better on 17, LateOn better on 5 |
| 28-cand latency | 0.16–0.19 s | 0.65 s | LateOn 3.5× faster (python per-doc calls; Rust re-measure pending, #3145) |

## int8 A/B (17.2 MB quint8 vs fp32, probe stratum)

Wash: 11 fixes / 13 breaks, identical rank on only 26/50, MRR .615 vs .630, negligible speed gain. Same verdict as the ettin family: fp32 is the artifact, int8 buys nothing (extends #3125).

## Mechanism of the adversarial loss

The probe corpus's 26 adversarial queries share zero tokens with their answers by construction ("swapping a temporary ticket for permanent keys" → OAuth code in auth_server.rs). MaxSim scores each query token by its best document token and sums — with no shared vocabulary, every per-token max is weak, so token-rich distractors (minified JS: thousands of generic tokens each accumulating small chance matches) out-accumulate the true but prose-heavy answer. A cross-encoder (ettin) reads query and slice *jointly*, so those chance matches get suppressed by context. This is the milder sibling of the Reason-32m failure: same length-accumulation weakness, much reduced by code tuning, not eliminated. LateOn's training diet (CoIR-style code QA: cosqa, CodeSearchNet, StackOverflowQA) also leaves the probe corpus's prose/log/markdown targets out of domain.

## Disposition

- **Judge seat: ettin-17m.** Adversarial paraphrase is quick's mission-critical tail; a 3.5× latency edge on a 0.65 s stage does not buy back 17-vs-5 quality losses.
- **Index slot: f2llm-80m, unchallenged.** Late interaction stores ~64 KB/chunk (~200× f2llm's 320 B) — ~64 GB at 1M chunks. MICE-P is worse (~350 GB): doc states are full-width hidden states.
- LateOn remains the engine behind ColGREP's persistent-index mode — different product, different storage regime.

## Reproducibility note (honest)

The original working dir `/tmp/opencode/lateon-probe/` was lost in the 2026-11-14 13:16 reboot **before staging** — a violation of rule #3144 (stage immediately). Numbers above were captured live in conversation and re-pinned to memory (#3168) before the wipe. Recovery is cheap and verified-scriptable: re-download model.onnx + tokenizer.json from the HF repo (sha above), and the probe scripts' logic is fully specified by this report's ceremony section against the gate pools at `results/eval-gate/` (which survived in-repo).
