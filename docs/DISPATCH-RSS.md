# DISPATCH — cut daemon RSS, generically

Self-contained. A fresh agent with no session context can execute this. Read
`AGENTS.md` first (it outranks this file), then `docs/isa/README.md` if you want
the hardware context.

Repo: `/media/ray/data/maintainance/basic-RE/egr`
Branch to work on: `master` (clean at the time of writing)

---

## 0. The goal, in one sentence

Halve the daemon's **peak** RSS when it loads a model, and shave its **steady**
RSS, using changes that live in the **shared loader** — they must help any model
shipping f16/bf16 weights, not just the judge we happen to run.

A change that only helps one model is the wrong seam. If you find yourself
editing `modernbert_scorer.rs`'s maths to save memory, stop.

---

## 1. The measurement that defines the target

A daemon holding the judge (`hs1`) on Vulkan, measured with `smaps_rollup` while
idle after one query:

```
VmRSS 281 MB      steady
VmHWM 965 MB      peak, reached at model load; the counter never falls

  Private_Clean  121 MB    binary 60 + libLLVM 35 + misc
  Private_Dirty  148 MB    tokenizer vocab ~60-80, cubecl/threads ~20-40, allocator arenas ~30-50
  Shared_Clean    10 MB
```

No `model.safetensors` mapping appears in the steady state — the weights are in
VRAM and the host copies were released. **The peak is the load path.**

### Where 965 comes from (arithmetic that matches the measurement)

| | MB |
|---|---|
| steady baseline | ~279 |
| `model.safetensors` read for one tensor (227 MB file; the embedding table is 196 MB) | +~196 |
| f16 → f32 conversion of that tensor, allocated whole | +~393 |
| slack | → 965 |

`src/infer/safetensors.rs::read_f32` does `vec![0u8; end-begin]`, reads it whole,
then builds a `Vec<f32>` of the whole tensor. For the 196 MB table, raw and
converted exist **at the same time**. That is the spike.

---

## 2. Change 1 — stream the conversion (the big win)

Add a bounded path to the reader, e.g.

```rust
pub fn read_f32_chunked(
    &mut self, name: &str, max_src_bytes: usize,
    mut sink: impl FnMut(&[f32], usize /*row*/, usize /*rows*/) -> anyhow::Result<()>,
) -> anyhow::Result<Vec<usize>>   // returns the shape
```

Read the source in slices (target **≤ 16 MB of source bytes at a time**),
convert each slice, hand it to the caller, free it. Keep `read_f32` exactly as it
is for small tensors; choose between them with a documented size threshold.

**Respect this constraint:** burn's `Tensor::from_data` takes a `TensorData` for
the whole tensor, so per-row upload is impossible. Two honest shapes:

- (a) convert chunks into **one** pre-allocated f32 buffer → peak = chunk + full f32 tensor
- (b) read+convert the source in chunks into one f32 buffer → peak = full f32 + 16 MB

**(b) is the achievable win** — it removes the 196 MB raw copy. Say which you
implemented and why. Do not claim (a)'s numbers for (b).

Consumers: `src/infer/burn_rt.rs` and `src/infer/modernbert_scorer.rs`. Both go
through `infer::load_scorer` / the `LoadedModel` seam, so the plumbing belongs
there.

Target: **`VmHWM` ≤ 500 MB.**

## 3. Change 2 — return freed arenas once, after load

glibc keeps freed blocks per thread. One `malloc_trim(0)` after a successful
model load returns them. **No new dependency** — declare it directly:

```rust
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}
```

Call once after load; log the return value on the debug path (stderr, suppressed
by `--quiet`). No-op on non-glibc targets. Target: **20-40 MB off `Private_Dirty`.**

## 4. Optional, only if the first two land early

- **Measure the tokenizer's share properly.** It is the largest single block in
  `Private_Dirty` (est. 60-80 MB for a 256k-token vocab) and the estimate is
  *inferred from mappings, not measured*. A/B with the vocab loaded vs not is a
  ten-minute run and would turn a guess into a number. Do NOT replace the
  tokenizer — that changes ranking and invalidates every index.
- **VRAM pool policy.** `cubecl`'s Adaptive pool holds peak-sized pages
  (~1.3 GB). Do **not** attempt this unless you can prove burn 0.22.1 exposes a
  budget; a previous investigation found `Device::vulkan()` takes no pool
  arguments. VRAM is not the user's complaint today — RAM is.

---

## 5. Acceptance

Report, for **before and after**, from the same daemon:

| metric | before | goal |
|---|---|---|
| `VmHWM` | 965 MB | **≤ 500 MB** |
| `VmRSS` steady | 281 MB | **≤ 260 MB** |
| `Private_Dirty` | 148 MB | lower, and state by how much |

Plus: **ranking byte-identical** (same query, same hits, same order, same
cosines), suite green (285 bin + 36 integration at the time of writing, 0
warnings), and at least one test for the chunked reader including the boundary
case where the row count is not a multiple of the chunk.

If `VmHWM` does not move, **say so with the numbers** — a measurement that
disagrees with the arithmetic is information, not a failure to hide.

---

## 6. How to measure (exact)

```bash
cd /media/ray/data/maintainance/basic-RE/egr
pkill -x egr; sleep 1                      # force a cold daemon
./target/release/egr quick "where is the embedding cache keyed" src --k 3 --json >/dev/null 2>&1
D=$(pgrep -x egr | head -1)
awk '/VmRSS|VmHWM/{printf "  %s %d MB\n", $1, $2/1024}' /proc/$D/status
awk '/^Rss:|^Anonymous:|^Private_Clean:|^Private_Dirty:|^Shared_Clean:/{printf "  %-16s %6d MB\n", $1, $2/1024}' \
    /proc/$D/smaps_rollup
```

Warm numbers (judge ms) come from `--json`: `timings_ms.judge`, `via_daemon`,
`judge_load`. A cold first call is expected to be seconds; label it.

---

## 7. Rules that cost afternoons here

- **Every cargo invocation** under the shared lock and the sentinel:
  `flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py --ceiling-ram 1700 -- timeout 1800 env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 cargo test --release`
- **`CARGO_BUILD_JOBS=2`, not 1.** At 4 GB available cargo defaults to 12, which
  is a coin flip at ~1.15 GB per rustc; at 2 GB it is dangerous.
- **Background timeouts.** If you launch a build as a background task, pass a
  timeout long enough for it — a build killed at a harness default of 30 min is
  not a build failure, and misreading it as one wastes an hour.
- **`$CARGO_TARGET_DIR/release/egr` is whatever was built LAST.** The default
  feature set is now `burn-vulkan-full`, so the binary is ~178 MB; assert
  `[burn] backend: vulkan (fused + autotuned GPU)` before quoting any GPU number.
- **Do not touch `Cargo.toml`** — a release lane owns the version, and adding a
  dep for `malloc_trim` is unnecessary (see the `extern "C"` above).
- **Never `rustfmt` / `cargo fmt` over the tree**: `probe/corpus/**` is the
  measurement fixture and reformatting it moves every banked number.
- File cap 35,840 B. `src/infer/mod.rs` and `safetensors.rs` are small; the
  consumers are not — check before you grow one.
- Zero warnings. One concern per commit. Commit WIP early; two lanes on this
  project have died mid-flight holding uncommitted work.
- Do **not** stage the untracked `bench/static-compare/`, `bench/coreb-gate/`,
  `src/bin/`, or the `bench-tools` hunks in `Cargo.toml`.

---

## 8. Things that look like wins and are not

- **Keeping f16 in VRAM and computing f16.** On this card f16 is 1:1 with f32
  (no packed math), so it saves bytes and saves no time — and `shaderFloat16` is
  false, so a kernel cannot even read f16 without hand-decoding. Separate task,
  separate gate.
- **Compressing the tokenizer or shrinking its vocab.** Ranking changes; every
  index invalidates.
- **Cutting `Private_Clean`.** It is file-backed and reclaimable — the kernel
  evicts it under pressure. Optimizing it improves a number, not headroom.
- **Reverting the GPU default** to save RAM. The GPU arm is already 250 MB
  *lighter* at steady state than the ort one.

---

## 9. Report format

1. One line per commit.
2. The before/after table above, with the raw `/proc` output you used.
3. Whether ranking is identical, and the suite counts.
4. What you could not achieve, with the measured reason.
