# REPORT — GPU judge as the shipped default (2026-11-24)

A complete record of this lane's work: what was asked, what was investigated,
what changed and why, what was measured, what it costs, and what is still open.
Every number below was printed by the release binary built during this work
(`178,272,720 B`, `2026-11-24 21:32`); nothing is estimated unless it says so.

---

## 0. The directive

Ray: *"gpu judge is not an option rather it should be the default path, specially
for egr quick."*

This overrules `docs/REPORT-T4.md`, whose recommendation was to keep the GPU
judge opt-in until two prerequisites existed. The directive did not make those
prerequisites optional — it made them work. T4 §3 named them:

1. a **named no-adapter error with a loud fallback**, because the GPU path
   panicked with exit 101 on any machine without a working Vulkan ICD;
2. the **Vulkan build shipped as the default artifact**, because a plain
   `cargo build --release` produced the 41 MB ort-only binary.

Both are implemented below, and both are measured.

---

## 1. Work log

### 1.1 Investigation (what the code actually did)

| question | finding |
|---|---|
| Where does the "no GPU" panic come from? | `cubecl-wgpu 0.11.4`'s `DeviceService::init` does `future::block_on(try_create_setup(..)).expect("Unable to acquire wgpu device")` **inside the client worker thread** (`DSD-4-8192` in T4's trace). `catch_unwind` on the caller cannot see another thread's panic, so the only fix is to not create a device at all — probe first. |
| Can the probe be cheap? | Yes: `wgpu::Instance::enumerate_adapters(Backends::VULKAN)` is synchronous in substance (an immediately-ready future natively), does not create a device, and needs no new dependency — `cubecl_wgpu` re-exports the exact `wgpu` cubecl links. Measured cost: **2 ms** per process. |
| Was `Default` available on `InstanceDescriptor`? | No (`wgpu-types 30` has only `new_without_display_handle*`); the probe builds the same descriptor cubecl builds (`runtime.rs:235`). This was caught by the first `cargo check`. |
| Can one runtime setting serve both seats? | No. `EGR_INFER_RUNTIME` is one global, but the two seats have different obligations: the index embedder's vectors are not runtime-keyed (flipping it puts burn kernels behind ort-named vectors — its own measurement), while the judge is one process's compute. Two resolvers were needed. |
| Does a `Score` request need the client's runtime? | No. The daemon keys residency on `(model_id, runtime)`, so `runtime: None` is a safe "decide on the machine that owns the GPU". A client-side probe would cost a wgpu `Instance` on every `quick` invocation for an answer the daemon already has. |
| What breaks if the judge defaults to burn? | A box with **only the ONNX pair** staged. `model.safetensors` is a second rendering; without it the burn seat is not ready, and `open_with`'s missing-artifact fallback lands on **embedder cosine** — a quality cliff dressed as a note. This needed a weights-aware resolver. |
| Did any existing code ask the wrong resolver? | Yes: `quick/embedder_scope.rs` decided whether stage 2 falls back to the embedder by asking the **embedder's** runtime. With two different defaults that becomes the wrong question. |

### 1.2 Code

| file | change | why |
|---|---|---|
| `src/infer/gpu.rs` **(new)** | `probe()` / `vulkan_ready()`: one `OnceLock`-cached adapter enumeration, one stderr line with the adapters and the probe cost | the non-panicking answer that makes the default safe; per-process so it can run before a client knows whether a daemon will serve |
| `src/infer/mod.rs` | `RuntimeKind::resolved_judge()`; `judge_request_runtime()`; `pub mod gpu` | two seats, two defaults (embedder `ort`, judge Vulkan); a pin always wins; `judge_request_runtime` returns `None` when unpinned so the daemon decides |
| `src/judge.rs` | `judge_runtime()` — `resolved_judge` + weights awareness (one `Once`-guarded note); `open_with`/`open` use it | a default must never turn a staged ONNX into the embedder fallback; an explicit `--infer-runtime burn` is still refused by name (naming `model.safetensors`) |
| `src/remote/score.rs` | `runtime: judge_request_runtime()` instead of `active_runtime_name()` | the client stops naming a runtime it would have to probe for; a pin (or a typo, refused by name) is still sent |
| `src/daemon/residents.rs` | `Score` with no runtime → `judge::judge_runtime()` (embedder path unchanged) | the daemon picks its own judge default, the same function `serve` warms with |
| `src/daemon/mod.rs` | `warm_judge` resolves via `judge::judge_runtime()` | warming the ort seat while requests default to burn would pay the load twice and warm the wrong one |
| `src/infer/burn_device.rs` | unset `EGR_BURN_DEVICE` → Vulkan when the probe is happy, else flex **with a line**; `device()` refuses Vulkan by name when no adapter | the flex default was the last thing making the GPU an opt-in; the named refusal converts "no driver" from exit 101 into constraint-10 JSON |
| `src/quick/embedder_scope.rs` | `stage_two_uses_embedder` asks `judge::judge_runtime()` | stop answering a judge question with the embedder's runtime |
| `Cargo.toml` | `default = ["burn-vulkan-full"]`; `cubecl-wgpu` as an optional dep wired into `burn-vulkan` | the shipped binary must contain the GPU judge. `cubecl-wgpu` is already in the tree at the same pinned version — it is how the probe reaches the `wgpu` cubecl links, so it adds no compile unit and no second copy |
| `AGENTS.md` | build discipline (every build now compiles the SPIR-V stack); the GPU bullet rewritten from "TARGET, later" to "DEFAULT, with the probe"; model seats; dependency list | the old text said the default build never links the SPIR-V stack, and that `burn_device` defaults to flex — both were true that morning |
| `SPEC.md` | §5.4 runtime bullets; **new §5.6** "Which runtime each seat uses" (seat table + the three safety rules) | the contract must state two defaults, not one |
| `CLI.md` | `--infer-runtime` row; the hs1 section | the flag table said "default `ort`"; that is now false for the judge |

### 1.3 Build

The GPU feature set had never been compiled on this box (`target/` had no
`burn_wgpu` artifacts), so this was a cold build of the whole SPIR-V stack.

- `cargo check --release` first (cheap): caught the `InstanceDescriptor::default()`
  error, passed on the retry in 1.3 s once dependencies were checked.
- `cargo build --release`, `CARGO_BUILD_JOBS=1`, `CARGO_INCREMENTAL=0`,
  `CARGO_PROFILE_RELEASE_DEBUG=0`, under `bench/tools/sentinel.py`:
  **21m 55s, exit 0**, binary **178,272,720 B** (was 41,118,776 B).
- Sentinel start line: `ram_avail 4129 MB, reserve 2200 MB -> child may use
  1929 MB`. The default reserve (2,560) would have refused the start at 4.1 GB
  available; 2,200 is the measured desktop floor, and the measured
  `pliron_spirv` peak (1,852 MB) fits under the 1,929 MB budget.

---

## 2. Measurements

### 2.1 The arms

Harness: `serve --detach --socket … --idle 600`, then three
`quick "where is the embedding cache keyed" probe/corpus --k 8 --json` runs.
Same binary, same corpus, same daemon code; the only difference is
`EGR_INFER_RUNTIME=ort` on the comparison arm.

| arm | run 1 (cold daemon) | run 2 | run 3 | runtime the binary printed |
|---|---|---|---|---|
| **default (no env)** | judge **13,559 ms**, total 13,660 | judge **380 ms**, total **472** | judge 383, total 477 | `judge: hs-rerank-1 [hs1] (burn, daemon — 0 ms load here)` |
| `EGR_INFER_RUNTIME=ort` | judge 1,318 ms, total 1,408 | judge 1,253, total 1,341 | judge 1,245, total 1,337 | `judge: hs-rerank-1 [hs1] (ort, daemon — 0 ms load here)` |

Warm: **3.3× faster on the judge** (380 vs 1,253 ms) and **2.8× end to end**
(472 vs 1,341 ms). The default arm used **no flag, no feature, no
`EGR_BURN_DEVICE`** — that is the point of the change.

### 2.2 The cost, stated first

The first query after a fresh `serve --detach` is **13,559 ms on GPU against
1,318 ms on ort**. The daemon's startup warm runs, but burn specialises kernels
per `(batch, sequence)` shape and a real query's 40-pair shape is not the
warm-up's shape — the same effect `docs/REPORT-T1.md` measured (2,037 ms for
the next shape after a warm, 120-289 ms for a repeat).

So the honest summary of the new default is: **one slow first query per shape
per daemon, then 3.3× on everything after.** A one-shot `quick` against a cold
daemon is slower than it was this morning. That trade is the default's real
price and it is not hidden in a footnote.

### 2.3 Probe cost

`[gpu] vulkan probe 2 ms: AMD Radeon RX 580 Series (RADV POLARIS10)
(DiscreteGpu), llvmpipe (LLVM 20.1.8, 256 bits) (Cpu)` — **2 ms**, once per
process, cached. The client-side probe is not a tax on `quick`.

### 2.4 The fallback (the reason the default is safe)

All three on the same binary with `VK_ICD_FILENAMES=/dev/null` — the T4 repro
for "a machine with no working Vulkan ICD".

| arm | result |
|---|---|
| default judge, no ICD | **exit 0**, judge on **ort** (`(ort, daemon — 0 ms load here)`), 2,185 ms cold |
| `EGR_INFER_RUNTIME=burn EGR_BURN_DEVICE=flex`, no ICD | **exit 0**, burn on flex (`(burn, daemon …)`) |
| `EGR_INFER_RUNTIME=burn EGR_BURN_DEVICE=vulkan`, no ICD | **exit 1**, one JSON object: `{"error":{"message":"… EGR_BURN_DEVICE=vulkan was requested but this machine has no usable Vulkan adapter: no Vulkan adapter found (missing or broken ICD: check \`vulkaninfo\`, or VK_ICD_FILENAMES). Run with \`--infer-runtime ort\` …"}}` |

Row 3 is the whole exercise: the identical request used to exit **101 with empty
stdout**. It now fails the way constraint 10 requires, and row 1 shows the
default never fails at all — it falls back and says so.

### 2.5 Why this seat at all (banked before the flip)

`bench/hs-rerank-1/gpu-gate/`, same weights, same pairs:

| shape | arm | judge ms (warm) | total ms |
|---|---|---|---|
| shipped 28-pair | ORT | 1,258-1,415 (med 1,299) | — |
| shipped 28-pair | burn-Vulkan | **316-324 (med 319)** | — |
| `quick` k=8, probe corpus | ORT | 830-891 | 919-981 |
| `quick` k=8, probe corpus | burn-Vulkan | **159-179** | **250-276** |

Numerics: logit cosine 0.9999937, ranking 24/24 EXACT on both flex and Vulkan.

---

## 3. Costs as paid

| axis | before | after |
|---|---|---|
| shipped binary | 41,118,776 B | **178,272,720 B** (4.3×) |
| cold build | ~10-20 s | **21m 55s** at jobs=1 (SPIR-V stack); incremental rebuilds ~10-20 s codegen + a multi-minute thin-LTO link |
| daemon VRAM | 0 (ort) | **+1,760 MB** while hs1 is resident |
| daemon system RSS (steady) | 530 MB | **~240 MB** (T4 §1) — the reason the GPU seat is the better default for this box |
| first query after a cold daemon | 1,318 ms | **13,559 ms** (per-shape kernels), then 3.3× faster |

---

## 4. Verification status

| check | status |
|---|---|
| `cargo check --release` with the GPU feature set | **passed** (after one API fix) |
| `cargo build --release` | **passed**, 21m 55s, sentinel exit 0, binary produced and measured |
| measurements §2.1-§2.4 | **run on the built binary**, outputs quoted verbatim |
| `cargo test --release` | **NOT RUN.** The test binary now compiles the GPU stack (the previously `burn-rt`-gated tests run in the default configuration for the first time); it needs ≥4,600 MB available for the sentinel gate. Not claimed as passing anywhere. |
| commit | **NOT MADE.** Thirteen paths are changed/added in the working tree (`Cargo.toml`, `AGENTS.md`, `SPEC.md`, `CLI.md`, six `src/` files, this report and `REPORT-GPU-DEFAULT.md`). `Cargo.toml` also carries another lane's uncommitted `bench-tools` hunk, so it needs partial staging. |

---

## 5. Open items this work creates or leaves

1. **Cold first query (13.6 s).** The daemon's warm does not cover the query's
   shape. Options: warm with the shape the pipeline actually builds (the static
   leg's `(batch, seq)` from the real depth/cap), or keep a shape-keyed warm set.
   This is now the largest latency item in `quick`.
2. **Suite on the GPU-default build** — the immediate next step.
3. **The embedder seat is untouched** (`search`/`index` still default to ort).
   Its vectors are not runtime-keyed, so the flip is allowed by the gate, but it
   needs its own measurement before anyone moves it.
4. **An adapter that enumerates but cannot be opened** still reaches cubecl's
   `expect`; distinguishing it costs a device creation on every start. Recorded
   in `src/infer/gpu.rs` rather than hidden.
5. **No `/dev/dri`-less machine was available**; the no-ICD env is the closest
   simulation (same caveat as T4 §5).

---

## 6. Reproduce

```bash
# build (GPU default features now)
env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 cargo build --release

# the two arms (each spawns its own daemon; run 2 and 3 are the warm numbers)
EGR_SOCKET=/tmp/g.sock ./target/release/egr serve --detach --socket /tmp/g.sock --idle 600
EGR_SOCKET=/tmp/g.sock ./target/release/egr quick "where is the embedding cache keyed" probe/corpus --k 8 --json
EGR_SOCKET=/tmp/g.sock ./target/release/egr serve --stop --socket /tmp/g.sock

EGR_INFER_RUNTIME=ort EGR_SOCKET=/tmp/o.sock ./target/release/egr serve --detach --socket /tmp/o.sock --idle 600
EGR_INFER_RUNTIME=ort EGR_SOCKET=/tmp/o.sock ./target/release/egr quick "where is the embedding cache keyed" probe/corpus --k 8 --json
EGR_INFER_RUNTIME=ort EGR_SOCKET=/tmp/o.sock ./target/release/egr serve --stop --socket /tmp/o.sock

# the fallback (no Vulkan ICD at all)
VK_ICD_FILENAMES=/dev/null ./target/release/egr quick "q" probe/corpus --k 8 --json          # exit 0, ort
VK_ICD_FILENAMES=/dev/null EGR_INFER_RUNTIME=burn EGR_BURN_DEVICE=vulkan EGR_NO_DAEMON=1 \
  ./target/release/egr quick "q" probe/corpus --k 8 --json                                     # exit 1, JSON
```

The full harness used for §2 is `/tmp/opencode/gpu/measure.sh` (disposable; the
numbers above are the record).

---

## 7. Files

```
src/infer/gpu.rs               new, the non-panicking probe
src/infer/mod.rs               resolved_judge, judge_request_runtime
src/infer/burn_device.rs       GPU default + named refusal
src/judge.rs                   judge_runtime (weights-aware)
src/remote/score.rs            runtime: None when unpinned
src/daemon/residents.rs        Score default = judge default
src/daemon/mod.rs              warm the judge's seat
src/quick/embedder_scope.rs    ask the judge's resolver
Cargo.toml                     default = ["burn-vulkan-full"], cubecl-wgpu
AGENTS.md / SPEC.md / CLI.md   the contract, corrected
docs/REPORT-GPU-DEFAULT.md     the flip's short report
docs/REPORT-GPU-DEFAULT-WORK.md  this document
```
