# bekko-a25m on CubeCL-Vulkan (RX 580) — 2026-11-15

Toolchain: burn 0.22.1 + burn-onnx 0.22, rustc 1.100.0 (built mid-probe; earlier
artifacts on 1.95). Device: Device::vulkan(Default::default()) ->
Device<Cube(Wgpu(WgpuDevice { backend: Vulkan }))> on AMD RX 580 (RADV
POLARIS10, Mesa 26.1.8). Vulkan instance 1.3.275 / device API 1.4.354.

## Results (second run; first run within noise)

| shape | wall | us/tok | tok/s |
|---|---|---|---|
| 32x700 | 9.36 s | 418 | 2,392 |
| 32x512 | 1.95 s | 119 | 8,403 |
| 32x128 | 5.98 s | 1,460 | 685 |  <- dispatch-bound anomaly, reproduced 2x
| 8x700  | 1.05 s | 187 | 5,348 |
| 28x160 | 1.71 s | 381 | 2,625 |

GPU busy: 100% for the whole run (amdgpu gpu_busy_percent). VRAM: 2,397 MB
peak of 8 GB (weights + wgpu staging + autotune scratch; allocator pins
freely — VRAM is treated as cheap). System RSS during run: 145 MB — the
arena left the system pool entirely. Load: 0.34-1.9 s (cold vs warm page cache).

Re-run (3rd) numbers in-session: 32x512 hit 7,246 tok/s. Variance between
runs on 32x512 is real (7.2K-8.4K); 32x700 stable ~2.3-2.4K tok/s.

## The four-backend table (this box)

| backend | 32x700 tok/s | peak sys-RAM | notes |
|---|---|---|---|
| ORT CPU | 2,793 | ~1.8 GB arena | baseline, masked quadratic attention |
| burn-flex CPU (rayon) | 2,237 | 218 MB | flash kernel, no grid materialized |
| candle | dead | - | no LayerNormalization handler |
| burn CubeCL-Vulkan | 2,392 | 145 MB | GPU busy 100%, VRAM 2.4/8 GB |

## Findings

1. The RX 580 runs the full 1,633-node bekko graph via CubeCL-Vulkan, end to
   end, no kernels missing on RADV/Polaris. The "no usable GPU on this box"
   note is dead for Vulkan compute (ROCm stays dead).
2. At 32x700 Vulkan ties burn-flex CPU and trails ORT. At 8x700 and 32x512 it
   is 2.6-3.6x faster than everything else measured. Shape sensitivity is
   extreme: 32x128 is dispatch-latency-bound (hundreds of tiny shader
   launches; ~20-50 us CPU->GPU handshake each) — reproduced on re-run, NOT
   a first-shape JIT artifact.
3. Polaris caveats: no native fp16 shader math (shaderFloat16 false) — fp32
   compute only, fine for bekko. Pre-RDNA scalar unit weaker at
   reductions/softmax. No banded/sliding-window kernel exists in any
   runtime's CPU or Vulkan path (ORT closed; burn's window param exists but
   tile-skip is unpatched) — the 9 local layers still pay full attention.
4. Numerics GPU-vs-ORT: NOT yet verified this run (harness printed outputs
   only for timing). Remains open, same priority as the tile-skip patch.

## Next

- numerics check GPU vs ORT (boxed)
- tile-skip patch benefits both CPU-flex and Vulkan paths
- bekko 3-stratum gate (CoREB/CoSQA/SO-QA) still unrun — the seat decision

Artifacts: model.bpk (199 MB, sha below), model-generated.rs (4,543 lines),
harness-main.rs + harness-Cargo.toml, vulkan-run.log, gpu-mon.log (1 Hz
amdgpu VRAM/busy trace).
8d47f236ca817ec035559c4f788852b7905c24aed3280aee0dc696bc60652877  bench/bekko-embedding-v1/vulkan-probe/model.bpk
