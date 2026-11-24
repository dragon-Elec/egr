# REPORT — the GPU judge is the default seat

2026-11-24. Ray: *"gpu judge is not an option rather it should be the default
path, specially for egr quick."* This reverses `docs/REPORT-T4.md`'s
recommendation to keep it opt-in, and it implements the two things T4 named as
the flip's prerequisites (§3.1, §3.2) rather than pretending they were optional.

**State at the time of writing:** code, build, docs and the arm-by-arm
measurements are in place; the cold build succeeded (`178,272,720 B`, 21m 55s,
jobs=1, sentinel exit 0) and the release binary was measured, not the previous
one. What is NOT done is the suite and the commit — §5 says so plainly, and
nothing here claims a number that the binary has not printed.

## 1. What changed

| file | change | why |
|---|---|---|
| `Cargo.toml` | `default = ["burn-vulkan-full"]`; `cubecl-wgpu` named as an optional dep | the shipped binary must CONTAIN the GPU judge, or "default" means "default after you find a build flag". The dep is already in the tree at the same pinned version (it is how `infer::gpu` reaches the `wgpu` cubecl links) — no new compile unit, no second copy. |
| `src/infer/gpu.rs` (new) | non-panicking Vulkan adapter probe, `OnceLock`-cached | cubecl's device init is `.expect("Unable to acquire wgpu device")` **inside its own worker thread**, so `catch_unwind` cannot see it and a no-ICD box exits **101** with empty stdout (T4 §2.1). This is the probe T4 said the flip cannot ship without. |
| `src/infer/mod.rs` | `RuntimeKind::resolved_judge()`, `judge_request_runtime()` | two seats, two defaults: the embedder stays `ort` (its vectors are not runtime-keyed and deserve their own gate), the judge goes to Vulkan. A pin wins over both. |
| `src/judge.rs` | `judge_runtime()` (weights-aware), used by `open_with`/`open` | with the GPU default, a box that staged only the ONNX pair would resolve burn, miss `model.safetensors`, and fall into `open_with`'s **embedder-cosine** fallback — a quality cliff dressed as a missing-file note. Unpinned burn downgrades to ort instead. |
| `src/remote/score.rs` | a `Score` request carries `runtime: None` when unpinned | the daemon owns the GPU. A client that probed would pay a wgpu `Instance` on **every** `quick` invocation to answer a question the daemon already answers. A pin is still sent verbatim (and a typo is still refused by name). |
| `src/daemon/residents.rs`, `src/daemon/mod.rs` | `Score` with no runtime and the startup warm both use `judge::judge_runtime()` | otherwise `serve` would warm the ort resident while requests defaulted to burn — paying the load twice, and warming the wrong seat. |
| `src/infer/burn_device.rs` | unset `EGR_BURN_DEVICE` → Vulkan when the probe is happy, else flex **with a line**; `device()` refuses Vulkan by name when there is no adapter | the flex default was the last thing that made "GPU" an opt-in. The named refusal is what turns "no driver" into constraint-10 JSON instead of a panic. |
| `src/quick/embedder_scope.rs` | `stage_two_uses_embedder` asks `judge::judge_runtime()` | it was asking the EMBEDDER's runtime whether the judge was staged; with two different defaults that answer is now the wrong question. |
| `AGENTS.md`, `SPEC.md` (§5.4, new §5.6), `CLI.md` | build discipline, seat table, flag text | the old text said "the default binary never links the SPIR-V stack" and "`burn_device` defaults to Flex"; both were true this morning. |

## 2. The mechanism, in three rules

1. **No adapter, no GPU judge.** `infer::gpu::probe()` enumerates Vulkan
   adapters through the wgpu that cubecl links (same crate, same instance), once
   per process. A miss → `resolved_judge` returns `ort` and prints one line.
2. **Weights-aware.** `model.safetensors` is a second rendering of the ONNX pair
   that `SHA256SUMS` pins; when only the ONNX is staged, an unpinned GPU choice
   downgrades to **ort**, not to the embedder judge.
3. **A pin is never overridden.** `--infer-runtime ort` stays a real escape
   hatch; `--infer-runtime burn` runs burn on flex (labelled) when there is no
   GPU; `EGR_BURN_DEVICE=vulkan` with no adapter is a named error.

## 3. Measurements

### 3.1 Why this seat (banked before the flip, `bench/hs-rerank-1/gpu-gate/`)

| shape | arm | judge ms (warm) | total ms |
|---|---|---|---|
| shipped 28-pair | ORT | 1,258-1,415 (med 1,299) | — |
| shipped 28-pair | burn-Vulkan | **316-324 (med 319)** | — |
| `quick` k=8, probe corpus | ORT | 830-891 | 919-981 |
| `quick` k=8, probe corpus | burn-Vulkan | **159-179** | **250-276** |

Numerics: logit cosine 0.9999937, ranking 24/24 EXACT on both flex and Vulkan.

### 3.2 After the flip (measured 2026-11-24, release build at HEAD)

Each arm: `serve --detach --socket … --idle 600`, then three
`quick "where is the embedding cache keyed" probe/corpus --k 8 --json` runs, no
env for the default arm and `EGR_INFER_RUNTIME=ort` for the comparison. Same
binary, same corpus, same daemon code — only the runtime differs.

| arm | run 1 (cold daemon) | run 2 | run 3 | runtime printed |
|---|---|---|---|---|
| default (no env) | judge **13,559 ms**, total 13,660 | judge **380 ms**, total **472** | judge 383, total 477 | `(burn, daemon — 0 ms load here)` |
| `EGR_INFER_RUNTIME=ort` | judge 1,318 ms, total 1,408 | judge 1,253, total 1,341 | judge 1,245, total 1,337 | `(ort, daemon — 0 ms load here)` |

So, warm: **3.3x faster** on this shape (380 vs 1,253 ms judge; 472 vs 1,341
ms end to end). The judge line itself proves which seat ran, and the two arms
differ only in the environment variable — the default arm needed no flag, no
feature and no `EGR_BURN_DEVICE`.

**The exception is the first query after a fresh `serve --detach`, and it is
large: 13.6 s against ort's 1.3 s.** The daemon's startup warm did run, but
burn specialises kernels per `(batch, sequence)` shape, and the real query's
40-pair shape is not the shape the warm-up used (`docs/REPORT-T1.md` measured
the same effect: 2,037 ms for the next shape after a warm). Every query after
that is 3-4x faster. That trade — one slow first query per shape per daemon,
3.3x on all the rest — is what the default now makes, and it is the open item
this flip creates rather than removes. Nothing here claims the first call is
fast.

Probe cost: **2 ms** per process (`[gpu] vulkan probe 2 ms: AMD Radeon RX 580
Series (RADV POLARIS10) (DiscreteGpu), llvmpipe … (Cpu)`), so the client-side
probe is not a tax on `quick`.

### 3.3 The fallback, which is the whole reason the flip is safe (measured)

All three on the SAME binary, with `VK_ICD_FILENAMES=/dev/null` (the T4 repro:
a box with no working Vulkan ICD).

| arm | result |
|---|---|
| default judge, no ICD | **exit 0**, judge on **ort** (`judge: hs-rerank-1 [hs1] (ort, daemon — 0 ms load here)`), judge 2,185 ms cold |
| `EGR_INFER_RUNTIME=burn EGR_BURN_DEVICE=flex`, no ICD | **exit 0**, burn on flex (`(burn, daemon …)`) |
| `EGR_INFER_RUNTIME=burn EGR_BURN_DEVICE=vulkan`, no ICD | **exit 1**, one JSON object: `{"error":{"message":"… EGR_BURN_DEVICE=vulkan was requested but this machine has no usable Vulkan adapter: no Vulkan adapter found (missing or broken ICD: check `vulkaninfo`, or VK_ICD_FILENAMES). Run with `--infer-runtime ort` …"}}` |

The third row is the point of the whole exercise: the same request used to exit
**101 with empty stdout** (T4 §2.1). It now fails as constraint 10 requires.

## 4. Costs, as paid

- **Binary:** 41,118,776 B → **178,272,720 B** (4.3x).
- **Cold build:** **21m 55s** at `CARGO_BUILD_JOBS=1`, sentinel exit 0, one
  `pliron_spirv` rustc inside the 1,929 MB budget (sentinel start line:
  `ram_avail 4129 MB, reserve 2200 MB -> child may use 1929 MB`). The default
  reserve (2,560) would have refused the start at 4.1 GB available; 2,200 is
  the measured desktop floor. Incremental rebuilds after this are ~10-20 s of
  codegen plus a multi-minute thin-LTO link.
- **VRAM:** +1,760 MB while the daemon holds hs1 (T4 §1), ≈290 MB less system
  RSS at steady state.

## 5. Suite

**NOT RUN yet, and therefore not claimed.** `cargo test --release` now builds
the test binary WITH the GPU stack (the previously `burn-rt`-gated tests run
for the first time in the default configuration; the model-loading burn test is
`#[ignore]`d). It needs ≥4,600 MB available for the sentinel gate. This is the
next step before any commit of this work.

## 6. What I could not do, stated

1. **A machine with no `/dev/dri` at all** — this box has a working GPU, so the
   no-ICD case (`VK_ICD_FILENAMES=/dev/null`) is the closest simulation, exactly
   as in `REPORT-T4.md` §5.
2. **An adapter that enumerates but cannot be opened.** The probe enumerates;
   a driver that survives instance creation and fails `request_device` still
   reaches cubecl's `expect`. Distinguishing it means creating a wgpu device on
   every start to ask a question whose answer is almost always yes. Recorded in
   `gpu.rs` rather than hidden.
3. **A flex-vs-ort judge number.** Flex is now the explicit null arm; nothing
   here claims a speed for it.
4. **The embedder seat is untouched**: `search`/`index` still default to ort,
   because a runtime flip there puts burn kernels behind ort-named vectors and
   needs its own measurement.
