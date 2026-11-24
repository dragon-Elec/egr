# REPORT — T4: should the GPU judge become the default?

2026-11-24. Task text: `docs/DISPATCH.md` §3 T4. Acceptance: a short written
recommendation naming the failure modes, and — only if flipping — the fallback
tested on a build without the feature.

## Recommendation: **keep it opt-in (option b). Do not flip yet.**

The speed case is real and large (below). The blocker is not speed: **on a box
with no Vulkan adapter the GPU path panics with exit 101** instead of failing
named, so making it the default would hand a large class of machines a crash
instead of a slower answer. That is measured in §3, and it is the one thing a
flip cannot ship without.

## 1. What the flip would buy (measured, same query, same corpus)

`quick "where is the embedding cache keyed" src --k 3`, warm daemon, 40 pairs:

| runtime | judge | total | binary | daemon RSS (steady) | VRAM |
|---|---|---|---|---|---|
| ort (default) | 1,536-1,627 ms | 1,907-2,070 ms | 41,130,568 B | 530 MB | 0 |
| burn-Vulkan | **281-289 ms** | **631-650 ms** | 178,235,056 B | **240 MB** | **+1,760 MB** |

Ranking is identical (logit cosine 0.9999937, 24/24 exact agreement — banked in
`bench/hs-rerank-1/gpu-gate/`). So the flip would make a `quick` run ~3x faster
and ~290 MB lighter at steady state, at the cost of a 4.3x larger binary, a
~1.76 GB VRAM reservation, and a 896 MB `VmHWM` spike during load (against
530 MB total for ort).

## 2. What a flip would have to handle — the failure modes, in order of severity

1. **No Vulkan adapter (the blocker).** Repro: `VK_ICD_FILENAMES=/dev/null
   EGR_BURN_DEVICE=vulkan <burn binary> quick … --infer-runtime burn --no-daemon`
   →
   ```
   [burn] backend: vulkan (fused + autotuned GPU)
   thread 'DSD-4-8192' panicked at cubecl-wgpu-0.11.4/src/runtime.rs:51:
   Unable to acquire wgpu device: AdapterUnavailable { … "no adapter found on the
   requested graphics API" }
   exit=101
   ```
   Exit **101**, a Rust panic, empty stdout — not constraint 10's JSON object and
   not a named error. This is the state of every machine without a working Vulkan
   ICD: headless servers, CI, most laptops with only a vendor blob, containers,
   and this box's own RX 580 with a broken RADV install. A default cannot depend
   on it; it has to be probed and *named* first.
2. **The default build has no burn at all.** `cargo build --release` produces the
   41 MB ort-only binary, and asking it for burn is already a clean named refusal
   (measured: `{"error":{"message":"daemon refused the score request: scorer
   'hs-rerank-1' on burn needs a binary built with the 'burn-rt' feature…",
   "hint":"retry; …"}}`, exit 1). A flip would have to move the *shipped artifact*
   to the 178 MB Vulkan build — a packaging decision (deps burn/wgpu/cubecl, a
   5 minute SPIR-V rebuild at 1,852 MB rustc peak), not a flag default.
3. **VRAM pressure from the desktop.** 1,760 MB is fine alone (8 GB card, 0.6 GB
   desktop), but the arena is cubecl's Adaptive pool holding peak pages: a second
   GPU consumer (browser with hardware acceleration, video, a game) can exhaust
   the card, and the failure shape there is the same panic as (1).
4. **Cold start.** Warming costs 2.1-3.2 s on Vulkan (measured, `REPORT-T1.md`)
   against 2.2 s on ort — comparable, but it is a *wait with a 5 s spawn budget*,
   which is why auto-spawn does not warm.
5. **Numerics.** Not a risk: ranking is exact agreement on the banked fixtures,
   and the 7.6e-2 logit delta is the ONNX's uint8 `tok_embeddings` against our
   f16, i.e. burn is the higher-precision side.

## 3. What would unblock a flip (in this order)

1. **A named no-adapter error with a loud fallback**: probe the adapter before
   creating the device; if absent, print one line (`burn: no Vulkan adapter — using
   ort`) and run the ort path. Test it with `VK_ICD_FILENAMES=/dev/null`, which is
   the reproduction above and needs no hardware. `--infer-runtime ort` must stay
   the explicit pin.
2. **Ship the Vulkan build as the default artifact**, or decide that a carve-out
   (`egr-gpu` binary) is acceptable — a packaging choice that does not touch the
   code path.
3. Only then flip the *judge* default (the embedder default is a separate
   question: an index's vectors are `model_id`-keyed, and the runtime is not in
   that identity, so an embedder flip would silently put burn kernels behind an
   ort-named index — allowed by the gate, but it needs its own measurement).

Until (1) and (2) are done, option (b) — opt-in via `--infer-runtime burn` plus
`EGR_BURN_DEVICE=vulkan` — is the honest default: a user who opts in has a build
with the feature and, by construction, a machine they chose to run it on.

## 4. Suite

No code changed in this task. Suite state: `docs/REPORT-T1.md` (263 / 0 / 3 + 34,
0 warnings).

## 5. What I could not do

- **Test "no GPU at all"** as distinct from "no Vulkan ICD". This box has a
  working GPU; hiding the ICDs is the closest simulation available and it exercises
  the same cubecl adapter-acquisition path. A machine with no `/dev/dri` at all
  would also fail `wgpu` adapter creation, but that is inference, not measurement.
- **Measure a fallback**, because there is none to measure yet — that is §3.1.
