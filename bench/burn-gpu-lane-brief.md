burn GPU backend — lane briefing (2026-11-17)

You are working on egr's alpha GPU inference path. Read docs/ADR-001-burn-gpu.md
before writing any code. It has the decision, the evidence, and the gates.

## RAM DISCIPLINE — non-negotiable, this box has OOMed repeatedly

- `free -h` AND `ps aux --sort=-rss | head` before anything heavy.
  Stop if <1 GB available or if a browser/orphan is eating the margin.
- Rust builds: `CARGO_BUILD_JOBS=1`, `debug=0`, no incremental, and a scratch
  target dir on `/media/ray/data/scratch/` (51 GB free). NOT `/tmp` — root
  disk is ~97% full and /tmp dies on reboot.
- **Feature-gate any backend you are not measuring.** Compiling burn's
  CubeCL/SPIR-V stack (pliron_spirv, reachable via the `vulkan` feature) peaks
  a single rustc at ~2.6 GB and has OOM-killed this box twice. Build
  flex-only by default; `--features vulkan` is a separate one-time build.
- A second OOM at jobs=1 is a wall to report, not a retry.
- Arm every command with a timeout. A wedged build looks identical to a
  working one.
- Do NOT build ml-drift or Dawn. Decision closed, see ADR §10.

## What is already decided — do not relitigate

- burn/cubecl on Vulkan is the GPU target. ORT CPU stays as baseline + fallback.
- **Measured 2026-11-17: 1,836 tok/s at 32×160 on the RX 580 vs ORT int8's
  1,012 — 1.81×, at 415 MB RSS and 2.9 GB VRAM.** The decision is validated.
- burn has NO integer GEMM on any backend (no i8xi8->i32). It is a bandwidth
  and VRAM play. Do not claim speed wins without measuring against MLAS.
- **We are dispatch-overhead-bound, not compute-bound**: throughput DEGRADES
  with sequence length (1,836 → 1,683 → 1,353 at 160/320/640) and we use ~1%
  of the card. Optimising arithmetic is wasted effort. Reduce dispatch count.
- burn-onnx's int8 IMPORT path is rejected — it dequantizes both operands to
  f32 per forward. If you need the graph, hand-write a burn Module.
- MX/two-level schemes are dequantized before the kernel even on GPU. Use
  plain Q4/Q8 with per-block scales.
- **Do not write gfx803 SASS or raw PM4.** Verified: gfx803 has no DP4A (an
  int8 dot4 costs 19 instructions) and no `v_pk_*` packed f16. The only win
  available below Vulkan is dispatch overhead, which fusion gets far cheaper.
- Vulkan must be runtime-probed optional. Absence of libvulkan -> CPU fallback,
  loud on stderr, one clean JSON object on stdout, exit 0.

## Start here

The probe already exists and runs: `/media/ray/data/scratch/gemma-burn`
(`gemma-burn-probe-vulkan`, positional shapes: `bench --device vulkan 32x160`).
embeddinggemma-2 runs on Vulkan today; Q8/flex embeddings match the ORT
reference.

**Highest-value next step: gate 3a in ADR §8 — dispatch reduction.** Verify
whether `burn-fusion` is enabled (it is a default feature of `burn-wgpu`, but
the probe disabled default features), then sweep batch size at fixed seq to
separate launch cost from compute. Target ≥3,000 tok/s at 32×160.

