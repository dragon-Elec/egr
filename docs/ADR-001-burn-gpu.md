# ADR-001 — burn/cubecl as egr's GPU inference backend

**Status:** accepted for egr alpha, 2026-11-17. Core assumption unmeasured — see §7.
**Supersedes:** nothing. **Related:** SPEC §5.4 (embedder contract), §11 (rejected
alternatives), AGENTS.md constraint 1 (single daemon owns the models).

---

## 1. Decision

egr alpha runs embedding inference through **burn + cubecl on Vulkan**, not ONNX
Runtime. ORT stays as the CPU path and as the regression baseline; it is not
removed.

This is a **VRAM play, not a throughput play.** It is adopted because system RAM
is the binding constraint on the target box and VRAM is idle capacity.

### 1a. Implementation status (2026-11-17, read from the tree — keep current)

| Piece | State |
|---|---|
| `src/infer/burn_rt.rs` (649 L) | **EXISTS, CPU only.** Hand-written forward for F2LLM's Qwen3 arch. `Device::flex()`, hardcoded. |
| `src/infer/ort_rt.rs` (205 L) | EXISTS, the baseline runtime |
| `src/infer/safetensors.rs` (221 L) | EXISTS, header parse via `proto::parse`, no serde_json |
| `src/infer/numerics.rs` (52 L) | EXISTS — `GATE_MIN_COSINE = 0.999`, one definition shared by test and `--check-burn vs-ort` |
| `Cargo.toml` | `burn = { default-features=false, features=["std","flex"], optional }`, `burn-rt = ["dep:burn"]` |
| GPU device | **NOT WIRED.** No `vulkan` feature, by deliberate choice (§6a). |
| **Vulkan probe** | **EXISTS and measured:** `/media/ray/data/scratch/gemma-burn`, 1,836 tok/s (§7) |
| embeddinggemma-2 in-tree | **NOT PORTED.** The in-tree burn module is Qwen3/F2LLM-shaped. |

So there are **two separate burn efforts** and they must not be confused:

- **`src/infer/burn_rt.rs`** — shipped-shape, CPU/flex, F2LLM, behind a feature.
- **`/media/ray/data/scratch/gemma-burn`** — probe-shape, Vulkan, embeddinggemma-2.

They share no code. The probe validated the GPU thesis; the in-tree module is the
seam. Merging them is the work.

---

## 2. Why — the constraint that forces it

The reference box is an i5-12400F with **~7.6 GB RAM shared with a desktop**,
of which roughly 2 GB is already gone. egr's own budget is ≤300 MB idle /
≤500 MB peak for the daemon. The RX 580 beside it has **8 GB of VRAM doing
nothing**.

That asymmetry is the whole argument. Every CPU-side option spends the scarce
resource:

| Option | System RAM cost | Verdict |
|---|---|---|
| ORT fp32 | 1.06 GB weights — over budget before activations | impossible |
| ORT int8 | ~275 MB weights + arena. Arena scales with `rows × max_len²` (#3136); measured 1.8 GB at 32×700 | works, barely, and fragments |
| burn-flex CPU | weights packed, but dequantizes each tensor to f32 per op (2.125N traffic vs 2N plain f32) | **worse than not quantizing** |
| **burn-cubecl GPU** | **145 MB system RSS measured**; weights live in VRAM | **fits** |

burn-cubecl moved the same model from ~1.8 GB of system arena to **145 MB RSS +
2.4 GB VRAM** at 2,392 tok/s. That is the only configuration that satisfies the
budget with room to spare, and it is the reason this ADR exists.

---

## 3. What burn actually gives us (verified against source, not docs)

All line references are the registry sources for the **0.22.1** version we
compile, not a git clone of burn's `main` (0.23-dev). The vendored clone that
used to live in `bench/runtime-docs/` was removed from history before the first
push — 94 MB and 14,457 files of upstream source is reproducible with `git
clone`, and GitHub rejects the 190 MB `.bpk` beside it. To inspect 0.23-dev
again, clone `tracel-ai/burn` into `.slim/clonedeps/repos/` per
`docs/CLONED-DEPS.md`.

**Real, modern quantization scheme layer.**
`cubecl-common-0.11.4/src/quant/scheme.rs:426` defines
`QuantValue{Q8F, E5M2, E4M3, Q4F, E2M1, Q2F, Q8S, Q4S, Q2S}` — nine variants,
including MX-style block formats — plus `ScaleDtype` for two-level
global+block scales, `PackedU32`/`PackedNative` sub-byte storage, and
`Calibration::AbsMean` for BitNet-style ternary.

**Per-tile dequant, inside the matmul.** This is the property that matters.
`burn-cubecl-0.22.1/src/kernel/matmul/base.rs` passes
`InputBinding::quantized(data, scale, ...)` into the kernel, and
`cubek-matmul-0.3.1/.../tile_quant_stage/mod.rs` stages the *packed* words into
shared memory and unpacks at the register read. **Only 1/8 the bytes cross the
VRAM bus.** No f32 twin is ever resident.

**A real GEMM stack.** `cubek-matmul` carries `cmma/` and `mma/` instruction
leaves (tensor cores), `plane_vec`, `register`, and `interleaved` fallbacks,
plus autotune and a vectorization planner. tract-wgpu by contrast is a scalar
f32 loop in WGSL — burn has the higher ceiling on any GPU with matrix hardware.

**Pure Rust, links in.** No runtime guest, no `.so`, no Python. The
`ort` crate's ~40 MB C++ guest disappears entirely. burn-onnx AOT compiles a
1,633-node graph to ~4,543 lines of generated Rust behind a `.bpk` weights file.

**Only path with a number on this exact card.** Vulkan/RADV measured
2,392 tok/s on bekko-a25m. tract-wgpu has never been timed on anything.

---

## 4. What burn does NOT give us — do not assume these

Recorded here because each one was mistaken for a win at some point in this
investigation.

**No integer GEMM. Anywhere.** There is no `i8×i8→i32` kernel in burn 0.22.1,
cubecl 0.11.4, or cubek 0.3.1. Every unpack lands in a float type and every MAC
is float. The int8 tensor cores a GPU physically has are never addressed. This
is **not a Polaris limitation** — cubek even refuses dequant on the fast
global-read paths (`"TMA doesn't support dequantizing on global read"`,
`global/read/strategy/base.rs:198,229`), so on Hopper the quantized path is
banned from the fastest memory route. Consequence: **burn cannot beat ORT
MLAS on raw compute**; it wins only where bandwidth, not ALU throughput, is
the limit.

**No model importer that keeps quantization.** burn-onnx *imports* int8 by
dequantizing both operands to f32 in the generated code
(`qlinear_matmul.rs:96-100`), then matmul, then requantize — fatter at peak and
slower than the same file in ORT. Safetensors is weights-only; the graph is
still hand-written Rust. **There is no path where an off-the-shelf quantized
artifact just runs.** That work is ours.

**MX / two-level schemes are the slow path.** `maybe_dequantize` at
`kernel/matmul/base.rs:44` pulls any global-scale scheme out to a full f32
tensor *before* the kernel. Use plain Q4/Q8 with per-block scales; avoid the
fanciest enum variants.

**No silent correctness fallback.** `launch_matmul_naive` dequantizes and retries
on any launch error. Correct, but it means a "quantized" run can silently
become an f32 run. Telemetry must report which path actually launched.

**`q_flip` is `unimplemented!()`** in cubecl-0.22.1 — a panic, not a fallback.

---

## 5. Polaris (RX 580, GCN 4.0) reality — measured on this box

`vulkaninfo` 2026-11-17: RADV POLARIS10, Vulkan **1.4.354**, API 1.4.354.

| Capability | Value | Consequence |
|---|---|---|
| `shaderFloat16` | `false` | f16 storage possible, f16 ALU not; expect f32 compute |
| `shaderIntegerDotProduct` | `true` | but **no** int8 GEMM in burn to use it |
| `integerDotProduct4x8BitPackedSignedAccelerated` | `false` | no DP4A-equivalent |
| `VK_KHR_cooperative_matrix` | **absent** | `cmma` leaf unusable → falls to `plane_vec`/`register` |
| Compute units | 36 | — |

So on our card burn lands on its vectorized-float leaves, not its tensor-core
leaves. Still better than tract's scalar WGSL loop, still nowhere near a
modern GPU.

**The shape problem is the real risk.** Measured throughput on this card is
strongly shape-dependent:

| Batch shape | tok/s | Note |
|---|---|---|
| 32×512 | 7,200–8,400 | best case |
| 28×160 | ~2,600 | **`quick`'s shape** |
| 32×128 | 685 | **dispatch-latency bound** |

Our `quick` path is 28 slices × ~110 words. That is the 2.6K row, and shrinking
the batch makes it *worse*, not better. **Vulkan dispatch overhead, not FLOPs,
is the enemy at our working shape.** Any GPU tuning must target fewer, larger
dispatches.

**Power.** ~97–103 W measured on an 80 W-capped card, with no software lever.
Sustained GPU inference on this box will run the card over its cap.

---

## 6. The contract problem this decision creates

egr's non-negotiable constraint is **one static binary**. burn keeps that
promise on the compute side (links in, no guest) but **breaks it at the
loader**: Vulkan requires `libvulkan.so.1` at runtime. RADV is present on
Linux desktops; it is **not** guaranteed on a bare server or a container.

Required design consequence:

- Vulkan must be a **runtime-probed optional backend**, never a hard link.
- Absence of a Vulkan loader → fall back to the ORT CPU path and **say so
  loudly** (constraint 6: no silent failures). Never fail to start.
- The daemon must report the active backend in `--json` so a run is never
  ambiguous about whether it was GPU or CPU.

### 6a. Why `vulkan` is deliberately NOT in the repo's Cargo.toml

`Cargo.toml` carries a comment saying **"Do NOT add `vulkan` here"**, and it is
correct: the CubeCL/SPIR-V stack behind that feature **measured 1,852 MB peak
rustc RSS at jobs=1/debug=0 (2026-11-17, avail floor 1,917 MB)**; the older
~2.6 GB figure was a colder, less-constrained build, and it **OOM-killed this
box twice on 2026-11-16**. The repo builds default
= flex-only; a GPU lane builds the Vulkan feature separately, once, on scratch
disk. This is a build-hygiene constraint, not a rejection of the GPU path — the
GPU path is the reason the feature exists at all.

---

## 7. Measured — the probe ran, 2026-11-17

`/media/ray/data/scratch/gemma-burn`, `gemma-burn-probe-vulkan`, RX 580 /
RADV POLARIS10, embeddinggemma-2 text tower (271M) fp32 weights.

| Backend | 32×160 | vs ORT | VRAM | Power | RSS |
|---|---|---|---|---|---|
| **burn/Vulkan** | **1,836 tok/s** (545 µs/tok) | **1.81×** | 2.9 GB | 79 W | 415 MB |
| ORT int8 (CPU) | 1,012 tok/s | 1.0× | — | ~65 W | 239 MB |
| burn-flex (CPU) | 428 tok/s | 0.42× | — | 19 W | 1,222 MB |

Load: 2.5 s, RSS +82 MB, VmHWM 1,069 MB. The decision is validated on the
budget axis and beats ORT on throughput. **Both were previously unknown.**

### 7a. It is overhead-bound, not compute-bound

| Shape | tok/s | µs/tok | VRAM |
|---|---|---|---|
| 32×160 | **1,836** | 545 | 2.9 GB |
| 32×320 | 1,683 | 594 | 3.5 GB |
| 32×640 | 1,353 | 739 | 5.5 GB |

Throughput **falls** as sequence length grows. A GPU that were compute- or
bandwidth-bound would improve with longer sequences (better arithmetic
intensity). Ours degrades, which points at per-dispatch launch overhead.

Sanity check: int4 weights for this model are 136 MB, which streams in ~0.53 ms
at 256 GB/s. We are spending 545 µs/token. **Roughly 1% of the card.**

Consequence: **do not optimise arithmetic.** Fusion and dispatch reduction are
the only levers that matter at this shape. See §8 gate 3a.

### 7b. Defect found: burn cannot do GQA on CubeCL

Probe output, unprompted:

```
[model] GQA: expanding KV heads x2 to match 4 query heads
        (burn's attention requires equal head counts on CubeCL)
```

burn's CubeCL attention requires equal query/KV head counts, so this model's
2 KV heads are expanded to 4. That inflates attention compute and KV cache by
2×. At our overhead-bound shape it may not be measurable yet, but it is wrong
and it is worth an upstream issue independent of any PR we make.

### 7c. VRAM is a live constraint, not headroom

2.9 GB at 32×160, rising to **5.5 GB at 32×640** on an 8 GB card that also
drives a desktop. An indexing run at long sequence could OOM the card or evict
the compositor. VRAM must be gated per-shape, not assumed.

---

## 7d. How far below Vulkan can we go — and is it worth it

Asked and measured 2026-11-17, because "use the GPU properly" invites the
question. Short answer: **the access exists, the benefit does not.**

### Access surface (all verified present on this box)

| Layer | Available | Note |
|---|---|---|
| Vulkan / RADV | ✅ 1.4.354 | what we use |
| `/dev/kfd` | ✅ | KFD topology: **gfx803, 144 SIMD16 (36 CU)** |
| `libdrm_amdgpu` | ✅ `.so` + headers | raw PM4 submission possible |
| clang `amdgcn` | ✅ `-mcpu=gfx803` emits ISA | verified end-to-end |
| ROCm / HIP | ❌ | absent, and Polaris is dropped upstream |

### What gfx803 actually lacks — compiled, not assumed

**No DP4A.** An int8 4-way dot product compiles to **19 instructions** of
`v_mad_u32_u24` — one MAC per instruction. Hardware with `v_dot4_i32_i8` does
it in one. This is silicon, not a software choice, and it is why ORT's int8
advantage is CPU-only on this card.

**No packed f16.** `v_pk_*` instruction count on gfx803 = **0**. Every f16 op
becomes extract-multiply-repack-convert-add (`v_mul_f16_sdwa` + `v_mul_f16_e32`
+ `v_or_b32` + two `v_cvt_f32_f16`). Packed f16 math arrived with Vega. So fp16
here is a **storage** format, not a compute format — the same conclusion
ml-drift reaches for the same hardware.

### Verdict on hand-written kernels

| Target | gfx803 | Why |
|---|---|---|
| int8 GEMM | ❌ | no DP4A — 19 instr/dot |
| packed f16 math | ❌ | no `v_pk_*` |
| fp32 FMA | ✅ | 6.17 TFLOPS ceiling |
| dispatch overhead | ✅ | the only real win |

The only thing hand-written ISA buys is dispatch overhead — and we are
dispatch-bound at ~1% hardware utilisation, so the win is real but **fusion
gets the same win for a fraction of the cost.** Raw PM4 means owning packet
format, fencing, memory allocation, and the shader ABI. Months, to recover
overhead we can delete by issuing fewer dispatches.

**Decision: use Vulkan, fix dispatch count. Do not write SASS/PM4.**
Revisit only if a future workload is genuinely compute-bound fp32 — which the
32×160 → 32×640 degradation says we are nowhere near.

---

## 7e. Weight format on gfx803 — measured ISA cost per format

Compiled with `clang --target=amdgcn--amdhsa -mcpu=gfx803`, one vector4 FMA:

| Format | Instructions | vs f32 | Verdict |
|---|---|---|---|
| **f32** | **4** (`v_mad_f32`) | 1× | baseline |
| **f16** | **15** (`v_fma_f16` + extract/repack) | 3.75× | storage only |
| **bf16** | **24** (`v_and`/`v_lshl`/`v_mac_f32`/`v_alignbit`) | **6×** | **worst** |

**bf16 is not bf16 math on this card.** clang widens to f32, multiplies, and
truncates back — twelve shifts/masks per four elements on top of the FMAs.
bf16 arithmetic needs RDNA3 (`v_dot2c_f32_bf16`). Vulkan confirms it: RADV
POLARIS10 advertises only `VK_KHR_shader_float16_int8`, **no
`VK_KHR_shader_bfloat16`**.

**Consequence — int4/Q4_0 strictly dominates both half-precision formats:**

| Weights | Size | Est. total VRAM | Compute cost |
|---|---|---|---|
| fp32 (measured) | 1,084 MB | 2,917 MB | baseline |
| f16 | 542 MB | ~2,375 MB | 3.75× slower |
| bf16 | 542 MB | ~2,375 MB | 6× slower |
| **Q4_0 / int4** | **136 MB** | **~1,969 MB** | **same as fp32** |

Q4 weights unpack to f32 and run `v_mad_f32` at full rate, so the 8× storage
saving is free. f16/bf16 take half that saving and pay a compute tax for it.

**Therefore: quantize to 4 bits, keep fp32 math.** Half-precision is acceptable
only as a *storage* format widened in the loader (which is what the probe's
`loader.rs` already does for BF16/F16) — never as a compute type.

Note the gap this exposes: burn has `QuantValue::Q4S/Q4F`, but no **Q4_0
(ggml block) reader**, so the existing `ggml-org/embeddinggemma-2-GGUF` Q4_0
artifact cannot be fed in directly. That reader is a better upstream ask than
any bf16 work.

---

## 7f. Which weight artifact burn-GPU actually consumes

**Decision: jayyun98 BF16 safetensors, quantized by us into burn's own schema.**
None of Google's published quantized artifacts are usable on this path.

| Artifact | Weight size | Usable by burn? | Why |
|---|---|---|---|
| Google QAT int4 (`.litertlm`, 165 MB) | 136 MB | ❌ | No converter exists outward (2,226 GitHub `litertlm` hits are all bindings). dtype-17 blockwise + 1,452 `STABLEHLO_COMPOSITE` + external `.weight` sections. Extraction is ~200–400 L whose hard part is tensor naming from op order. |
| `onnx-community/model_q4.onnx` (174 MB) | 136 MB | ❌ | `com.microsoft.MatMulNBits`; burn-onnx dequantizes both operands to f32 **every forward** (§4). |
| `ggml-org/...-GGUF` Q4_0 (175 MB) | 136 MB | ❌ | burn has no ggml Q4_0 block reader; `Q4S/Q4F` are its own schemes. |
| **jayyun98 BF16** (542 MB) | 542 MB | ✅ | Provenance-verified (`max_abs_diff 0.0`); the probe's `loader.rs` already widens BF16→f32. |

Then burn `QuantStore::PackedU32` holds them 4-bit in VRAM with per-tile unpack,
so we get 136 MB of weights while the compute stays `v_mad_f32` — exactly what
§7e says gfx803 wants.

### 7f.1 Order of work — scheme first, quality second

**Do not start with a cosine sweep.** `maybe_dequantize`
(`cubek-matmul-0.3.1/src/kernel/matmul/base.rs:44`) dequantizes any **two-level
(global + block scale)** scheme to a full f32 tensor *before* the kernel. Pass a
global scale and the weight footprint silently returns to 1,084 MB while the
caller believes it is 136 MB.

1. Load with `Q4S` **per-block, no global scale** → assert weights-resident VRAM
   ≈ 136 MB. This is a telemetry read, not a quality test.
2. Only then run cosine vs the fp32 golden against `GATE_MIN_COSINE` (0.999,
   `src/infer/numerics.rs`).
3. If it fails: fall back to **bf16 on disk, widened to f32 in the loader**
   — 542 MB on disk, lossless numerics, still zero compute penalty on gfx803.

**Terminology note — the card never sees bf16.** "bf16 as storage" means the
*safetensors file* is bf16; `loader.rs:103-127` widens it on the host with an
exact bit shift (`f32::from_bits(u16 as u32) << 16`, no rounding loss) and the
tensor uploaded to the GPU is plain f32. gfx803's lack of bf16 arithmetic is
therefore irrelevant to this choice — the only cost of bf16-as-storage is that
VRAM is 4 B/param after widening, i.e. 1,084 MB of weights, which is precisely
what the Q4 path exists to avoid.

Expected quality cost of our own PTQ Q4: **~12% top-1 churn class** (the
published PTQ figure), versus Google's QAT at −0.5 MTEB pts. Stated as the
cost of the 406 MB we get back.

### 7f.2 Probe defect found while writing this

The probe currently loads `/media/ray/data/scratch/gemma-burn/weights/model.safetensors`
— **1.49 GB, 1,376 tensors, prefixes `audio_tower`/`vision_tower`/
`embed_audio`/`embed_vision`/`language_model`**. It reads only the
`language_model` prefix, so the 415 MB RSS figure is honest, but it mmaps 3× the
file it needs and pays for it at load (2.5 s). **Switch the probe to the
text-only tower** — ~542 MB, same numerics, faster load. Free.

Already on disk under `models/embeddinggemma-2/`: `model.onnx_data` 1,034 MB
(fp32) and `model_quantized.onnx_data` 299 MB (int8). Neither is Q4, and neither
is a burn artifact — they are the ORT baseline's files.




---

## 8. Gates before alpha ships

Ordered, each one cheap-first. None may be skipped; a failure at any gate
returns the decision to §9.

1. **Graph port.** embeddinggemma-2 as a burn `Module` from the jayyun98
   safetensors tower; mean-pool + 512→768 projection; cosine vs the
   sentence-transformers fp32 reference on ~20 probe chunks. **Target: max
   abs diff < 1e-3, cosine > 0.9999.** Fails → stop, this is the long pole.
   *Status 2026-11-17: a port EXISTS in `/media/ray/data/scratch/gemma-burn`
   and its Q8/flex embeddings match the ORT reference (see compare.py).
   Re-run that comparison for the Vulkan path specifically before calling
   this gate passed.*
2. **Quant sanity.** Same graph with int8/Q4 params; cosine vs the fp32 golden
   reference. **Target: cosine > 0.995**, matching the published
   weight-only-int8 evidence (cos 0.99976–0.99989).
3. **Shape sweep on the real card.** `quick`'s 28×160 plus 32×512 and 32×1024,
   measuring tok/s and wall-clock for a 28-slice rerank. **Target: < 5 s for a
   typical tree**, and dispatch count reported per forward.
3a. **Dispatch reduction — the was-highest-value open lever.** §7a shows we are
   launch-bound at ~1% utilisation. **Resolved 2026-11-17 by the four-arm
   attribution bench (§8a)**: `autotune` alone is the win (+27% at 32×160,
   +89-90% at the 700-token indexing shapes), `fusion` alone buys +1-3% at
   700 tokens and is slightly negative at 32×160, and the two together add
   only 3-7% over autotune alone. The earlier "1,836 tok/s un-fused
   baseline" was itself a protocol artifact — measured with autotune bleed
   in the window; the true steady state at 32×160 is **2,370 tok/s** on the
   full arm. The remaining launch-bound gap to the ≥3,000 target is still
   open, but the zero-code lever is spent: ship config is `burn-vulkan-full`.
3b. **GQA defect.** §7b — burn expands KV heads 2→4 on CubeCL. Decide whether
   this is measurable at our shape; file upstream regardless.
4. **VRAM + RSS gate.** Peak RSS and peak VRAM across the sweep. **Target:
   ≤500 MB RSS**, VRAM within the card's 8 GB with headroom for a desktop.
   §7c: 5.5 GB at 32×640 means this can fail at long sequence.
5. **Fallback proof.** Run with `VK_ICD_FILENAMES` pointed at a nonexistent
   path. Must fall back to CPU, emit one clean JSON object, exit 0.
6. **Rank gate.** The existing eval gate on the probe corpus, GPU vs CPU
   baseline. **Any rank regression blocks the swap** (#3125: int8 on a
   cross-encoder was rank-lossy; the same suspicion applies here until
   disproven).

### 8a. Four-arm attribution bench — fusion vs autotune vs both (2026-11-17)

Four binaries at ONE commit (`dc7624d`), differing only in the burn-wgpu
feature line: baseline `burn-vulkan` (std+vulkan), `burn-vulkan-fused`
(fusion only), `burn-vulkan-autotuned` (autotune only), `burn-vulkan-full`
(both). Announce-line identity verified per arm before any number was read —
each binary names its own feature state, and a mismatch would have voided the
run (the announce hole that would have made the full arm print "fusion off"
with everything on was caught and fixed in `dc7624d`: the cfg! flags and the
burn-wgpu features must be set by the same declaration). Protocol: per-shape
warmup (one discarded forward, reported as warm_ms) then the timed forward —
the earlier single global warmup at 16 words let the first measured shape
absorb autotune and produced an 18,210 ms artifact at 32×160. Artifacts:
`bench/embeddinggemma-2/bench4/`.

Steady-state tok/s (timed run after per-shape warmup):

| shape | baseline | fusion-only | autotune-only | full |
|---|---|---|---|---|
| 32×160 (quick) | 1,814 | 1,785 | 2,312 | **2,370** |
| 32×700 (index) | 895 | 921 | 1,691 | **1,804** |
| 8×700 | 892 | 923 | 1,694 | **1,811** |

VmHWM 1,071-1,084 MB across all four (feature choice does not change RAM).
Numerics: fusion-only vs baseline cosine 1.000000000000000; autotune-only and
full both 0.999999999999450 — far above the 0.999 gate; fusion changes launch
count, never arithmetic, and the numbers agree.

**Verdict.** The 1.7-1.9× measured in the first fused-vs-unfused null test was
AUTOTUNE'S WIN misattributed to fusion — the original two-arm design enabled
both features and could not separate them. Fusion alone is ≈0; autotune is
the lever. Ship config: `burn-vulkan-full` (best everywhere, no measured
downside, fusion rides along at negligible cost).

**Autotune warmup cost, per shape, per process** (burn-wgpu `persistence` is
off, so nothing is cached to disk): 29.7 s / 18.4 s / 3.3 s on the autotune
arms for 32×160 / 32×700 / 8×700. For a daemon-shaped workload, enabling
`persistence` converts repeated per-shape warmups into a one-time
disk-cached cost — deferred until after attribution, now priced.

**Port-vs-probe reconciliation.** The earlier 1,642-vs-1,838 gap at 32×160 was
the old protocol's bleed, not port cost: with per-shape warmup the port's
steady state (2,370 full arm) vs the probe's 1,836-1,838 shows the port costs
nothing measurable — port steady state EXCEEDS the old probe numbers because
the probe's figures carried autotune bleed in the measured window.

---

## 9. If a gate fails

Return to the ORT+int8 CPU path and record the failure in SPEC §11. The
watchlist entry, verbatim, is the gate that failed and the number it produced.

---

## 10. Rejected alternatives — with the reason

| Engine | Why not |
|---|---|
| **tract** | Best *CPU* engine we found — `avxvnni_mmm_i32_8x8` with `VPDPBUSD`, gated on `isa(X86_64Avx2, X86_64AvxVnni)`, the 12400F's exact ISA. But its GPU path is a scalar f32 WGSL loop, 8×8 tile, two barriers per 32-element block, hand-rolled f16→f32 bit-twiddling. Lower GPU ceiling than burn by source. Keep it as the CPU upgrade candidate. |
| **ml-drift** | GPU-only, **no CPU path at all**, no model importer, and on Polaris it degrades to fp32 (`shaderFloat16=false`, no cooperative matrix). Its AMD arch table matches `"gcn-4"` but nothing in the tree ever emits that token, and it hardcodes 16 compute units where the card has 36. Zero AMD discrete-GPU numbers published. Worth stealing the *pattern* (int4 packed + per-tile in-kernel dequant), not the dependency. |
| **candle** | Dead on our path: no `LayerNormalization` handler, 27 unhandled nodes on the bekko graph. No TFLite reader, no gemma-embedding model. |
| **llama.cpp sidecar** | Correct and mmap-friendly, but slowest CPU path measured on this class, and a sidecar reintroduces persistent state the design rejects. |
| **LiteRT / `.litertlm`** | The int4-QAT weights are a *separate QAT finetune*, not a requant of the published checkpoint — they exist in no other file and cannot be regenerated. Container is a one-way door with no public converter outward. |

---

## 11. Open questions

- **`burn-fusion` is OFF in the build that produced 1,836 tok/s — RESOLVED
  2026-11-17.** Traced through the feature graph: our probe declares
  `burn = { features=["flex"], default-features=false }` + `vulkan`;
  `burn/vulkan` → `burn-core/vulkan` → `burn-wgpu/vulkan`, and `burn-wgpu` is
  declared with `default-features = false` upstream (burn-core's
  `[dependencies.burn-wgpu]`), so `burn-wgpu/vulkan = ["cubecl/vulkan",
  "burn-backend/cubecl-vulkan"]` is all that lands. That does **not** include
  `fusion`. `burn-wgpu`'s `default = ["std", "autotune", "fusion", ...]` is
  bypassed. **Therefore both `fusion` and `autotune` were compiled out of the
  1,836 tok/s measurement.** The headline number is the un-fused,
  un-autotuned figure — the largest lever on our dispatch-bound problem has
  never been pulled.
- **Where exactly do the 545 µs/token go?** Count dispatches per forward. If it
  is ~300 launches, launch overhead is the whole story and §8 gate 3a is a
  near-certain win.
- **Burn's GQA limitation.** §7b — does the 2→4 KV expansion cost measurable
  time at our shape, and is it an upstream bug or a documented constraint?
- **Weights residency across calls.** Whether `.bpk` params stay packed between
  forwards or re-expand. Decides whether the 415 MB RSS holds under sustained
  load.
- **Power under sustained indexing.** 79 W measured on a 20 s bench; the bekko
  run measured 97–103 W on an 80 W-capped card with no software lever.
  Sustained indexing may run the card over cap for minutes.
- **VRAM at long sequence.** 5.5 GB at 32×640 on a shared 8 GB card.

---

## 12. Consequences accepted

1. We become **burn's first consumer for encoder-class embedding inference**.
   No prior art, no other project to copy a working `Module` from. Support
   burden is ours.
2. We carry two inference paths (ORT CPU + burn GPU) through alpha. Two paths
   mean two sets of numerics and a divergence risk that must be gated (§8.6).
3. We add a **runtime** dependency on `libvulkan.so.1` that the static-binary
   contract did not previously have, mitigated by §6.
4. We spend VRAM and power to buy system RAM. On a box where RAM is the
   binding constraint, that is the correct trade — but it is a trade, and it
   should be re-examined if the target hardware changes.
