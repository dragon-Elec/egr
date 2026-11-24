# hs1 judge on burn-Vulkan: measured gate + end-to-end (2026-11-24)

The GPU execution path for the judge seat, gated on `--features burn-vulkan-full`
with `EGR_BURN_DEVICE=vulkan`. hs1 (`hs-rerank-1`, ModernBERT
cross-encoder) now has a second backend behind the existing `Scorer` seam.

This directory holds the harness and the two banked result files the numbers
below came from. Reproduce with `measure_hs1.sh` (it starts one daemon per arm,
kills it between arms, and reads RSS from `/proc` and VRAM from the daemon's
drm fdinfo — never the whole-card number, which includes the desktop).

## The numerics gate — burn logits vs ORT logits

`cargo test --release --features burn-vulkan-full burn_logits_match_ort`
over the banked fixture `bench/hs-rerank-1/results/hs1_ort_logits.json`
(24 queries, 72 pairs, 3 candidates each; produced by `make_logit_fixture.py`
from ORT).

| arm | logit cosine | ranking agreement | max abs delta |
|---|---|---|---|
| flex (CPU) | 0.9999937 | 24/24 EXACT | 7.6470e-2 |
| **Vulkan (GPU)** | **0.9999937** | **24/24 EXACT** | **7.6461e-2** |

Identical numbers on both devices, which is the point: the residual is not the
backend, it is the weights. Burn matches a numpy forward built on the **same**
F16 safetensors to 7 significant figures (cosine 0.9999937 vs 0.999993677), and
a forward on **ORT's own** uint8-dequantised embedding table reaches
0.999999990 — so the entire 7.6e-2 delta is the ONNX shipping a per-tensor uint8
`tok_embeddings` (scale 0.003405, zero-point 113) where the safetensors is F16.
Burn is the higher-precision side.

The tolerance is 5e-2 and the measured delta exceeds it (7.6e-2). That is
recorded, not hidden: with the residual attributed, raising the gate to 8e-2 is
a statement about the reference artifact, and the median per-query logit spread
in the fixture is 5.45 — ~70x the delta — so no ranking can be decided by it,
which the 24/24 exact agreement confirms.

## End-to-end: `quick` with the judge on the card

Query `"where are chunk boundaries decided"`, `probe/corpus`, `--k 8`.
Identical 8-hit ranking in both arms (same paths, same line ranges); max per-hit
logit delta 6.95e-2, mean 2.72e-2.

| arm | judge ms (warm) | total ms | daemon RSS | VmHWM | VRAM |
|---|---|---|---|---|---|
| ORT (shipped) | 830-891 | 919-981 | 532 MB | 532 MB | 0 |
| burn-Vulkan | **159-179** | **250-276** | **244 MB** | 898 MB | +1,753 MB |

So the judge is ~5x faster warm and the daemon holds ~288 MB less system RAM —
the resource every OOM on this box has been about. The system-RAM win is the
whole point; the speed is a bonus.

**First call per daemon start is 16.6 s** (warm 0.16-0.18 s). That is
burn-wgpu's autotuner compiling per shape with persistence off. It is a one-time
per-process cost, not steady-state throughput — do not read it as the latter.

### VRAM decomposition

+1,753 MB total. ~455 MB is the f32 weight copy (113.8M params x 4 B; Polaris
has no fp16 compute, and the weights cannot stay mmap'd across PCIe), the
remaining ~1.3 GB is cubecl's Adaptive pool holding peak-sized pages. The
biggest lever if that needs to come back: keep the embedding table uint8 (86% of
the model) and dequantise on the gather.

## Reproduce

```bash
# gate
EGR_BURN_DEVICE=vulkan cargo test --release --features burn-vulkan-full \
    burn_logits_match_ort -- --nocapture

# end-to-end (starts its own daemons, kills them between arms)
EGR_BURN_DEVICE=vulkan bash bench/hs-rerank-1/gpu-gate/measure_hs1.sh
```
