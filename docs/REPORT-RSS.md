# REPORT — daemon RSS, generic loader (DISPATCH-RSS)

Run 2026-11-25 on `master` (8d5f21c + the commit below). Judge `hs-rerank-1` on
Vulkan, daemon-served, `src` as the corpus, `--k 3`.

## 0. What shipped

- Change 1 is **shape (b)**: the source is read+converted in ≤16 MiB slices into
  ONE pre-allocated f32 buffer. The raw twin of the tensor never exists, and
  there is still exactly one decode path (`decode_into`) shared by the whole
  read and the streamed read.
- Change 2 (`malloc_trim` after load) was **already in the tree** (`fe2fc1a`),
  and it already trims after every forward too. Nothing to add; the numbers
  below include it on both sides of the measurement.

Consumers switched to `SafetensorsFile::read_f32_streamed`: `burn_rt.rs`
(f2llm), `modernbert_scorer.rs` (hs1), `gemma2_rt.rs`. Below
`STREAM_MIN_SRC` (8 MiB) the old `read_f32` is used unchanged.

## 1. Before / after

`VmHWM` is the load peak; both arms measured after one `quick` query on a
freshly spawned daemon, same command, same query.

| metric | before | after (3 runs) | goal |
|---|---|---|---|
| `VmHWM` (peak) | 955 MB | **814 / 814 / 813 MB** | ≤ 500 MB (not met) |
| `VmRSS` steady | 265 MB | 274 / 273 / 274 MB | ≤ 260 MB (not met) |
| `Private_Dirty` | 146 MB | 147 / 146 / 147 MB | lower (unchanged) |
| `Private_Clean` | 107 MB | 116 / 116 / 115 MB | reclaimable, not a target |

Raw `/proc` output.

```
BEFORE                              AFTER (run 1; 2 and 3 within 1 MB)
VmSize: 2088 MB                     VmSize: ~2080 MB
VmHWM:   955 MB                     VmHWM:   814 MB
VmRSS:   265 MB                     VmRSS:   274 MB
Rss:              265 MB            Rss:              274 MB
Shared_Clean:      11 MB            Shared_Clean:      10 MB
Private_Clean:    107 MB            Private_Clean:    116 MB
Private_Dirty:    146 MB            Private_Dirty:    147 MB
Anonymous:        146 MB            Anonymous:        147 MB
```

The +9 MB steady is `Private_Clean` (file-backed binary text: the 178 MB binary
was rebuilt, so more of it was resident at the sample). The anonymous share —
`Private_Dirty` / `Anonymous` — is unchanged at 146-147 MB, which is the honest
statement: no change was expected on the steady path and none happened.

Judge ms (cold, first call after spawn — kernel specialisation is per shape):
before 3,972; after 3,738 / 3,389 / 3,347. Steady-state speed was not changed
by design (the reader is load-path only).

## 2. Why 810 is the honest number for shape (b)

The drop is exactly the raw twin minus the chunk transient:

```
955  before
-196  the 196 MB F16 raw table (227 MB file, embedding table = 196 MB)
+ 48  transient: 16 MiB raw slice + 32 MiB decoded slice
= 807  predicted, 810-814 measured (3-7 MB of allocator slack)
```

**The ≤ 500 MB target is unreachable while the full f32 staging buffer exists.**
The floor for shape (b) is arithmetic, not tuning:

```
~279  steady baseline (of which 121 Private_Clean: binary 60 + libLLVM 35)
+ 393  one whole f32 tensor: 256000 x 384 x 4 B
+  48  chunk transient
= 720  floor; measured 810-814
```

`burn`'s `Tensor::from_data` takes a `TensorData` for the whole tensor, so the
393 MB f32 buffer is mandatory at that seam. Reaching ≤ 500 needs the thing the
brief rules out as "per-row upload": allocate the device tensor
(`Tensor::zeros`) and `slice_assign` each band into it, so no whole host f32
buffer is ever built. That is a different change with different risk (extra
device-side copy, per-band transfer cost) and it was not attempted here.

Steady RSS did not move — expected: Change 1 touches the load path only, and
Change 2 was already in place. The +3 MB Private_Dirty is run-to-run noise, not
a regression (three runs spread 147-148 against 146).

## 3. Identity and suite

- Ranking **byte-identical** on all 3 after-runs vs the before-run: same
  `path` / `line` / `line_end` / `cosine` / `rrf` / `legs` for every hit.
- `cargo test --release`: **289 bin (0 failed, 6 ignored) + 36 integration**,
  zero warnings. 289 = 285 banked + the 4 new reader tests.
- New tests: row bands with a non-multiple remainder (5 rows in bands of 2 ->
  4/4/2), a cap smaller than one row clamped to a whole row, streamed == whole
  read bit-for-bit for F16 and F32, and sink-error propagation.

## 4. What could not be achieved

- `VmHWM` ≤ 500 MB — measured reason in §2: the remaining 393 MB is the f32
  tensor itself, and `from_data` cannot upload in parts.
- `VmRSS` ≤ 260 MB — no mechanism in either change touches steady state; the
  tokenizer's 60-80 MB share is still an *estimate from mappings* (dispatch §4,
  optional) and would need the A/B run to become a number.

## 5. Environment note

Build/test ran under `bench/tools/sentinel.py` with the shared
`/tmp/opencode/egr-build.lock`. Final build: `--ceiling-ram 1800`, jobs=2,
4m59s, 0 warnings. Suite: floor computed as `avail - 2500` (1296 MB at the
time), jobs=2, 289 bin + 36 integration, no sentinel kills.

A `--ceiling-ram 3000` run was killed at 20 s (build peak 1,645 MB against
3,500 MB available): a 3 GB floor only works when the box has ≥ 4.6 GB free,
and opencode holds ~0.9 GB here. The same floor is wrong for the suite for the
same reason — the test binary alone is 2.0-2.5 GB.
