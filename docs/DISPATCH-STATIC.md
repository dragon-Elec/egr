# DISPATCH — the daemon holds static models (ONNX first, then burn)

Read `AGENTS.md` first. It outranks this file.

Repo: `/media/ray/data/maintainance/basic-RE/egr`, branch `master`.

---

## 0. The defect, in one paragraph

Constraint 1 says the daemon holds the session and schedules. For `quick`'s
stage 1 that is false today: `src/quick/potion.rs:134` builds its own ORT session
inside the **client** process, scores every chunk there, and hands the daemon only
28-40 finished `(query, slice)` pairs to judge. Measured consequence: the client
peaks at **273 MB** for a 1.4 MB tree, the daemon's RSS does not move during a
`quick` call (277 before, 277 after), and a static model is running outside the
process that is supposed to own runtimes.

The task: make the daemon able to hold **any** static (model2vec-style) model and
serve it, ONNX first, then burn flex, then burn Vulkan. `quick` keeps its
behaviour; only the owner of the session changes.

## 1. What the model actually is

potion-code-16M-v2 is a static embedding table, not a transformer:

```
Gather -> DequantizeLinear -> Mul(mask) -> ReduceSum -> Div -> ReduceL2 -> Div
```

| | |
|---|---|
| table | 63,457 x 256, uint8 |
| dequant | `(q - 126) x 0.04673713` |
| output | 256-dim, mean over real tokens, L2-normalised (the graph does it) |
| weights file | `models/potion/model_int8.onnx` (16 MB) |
| cost | 0.16 ms/chunk CPU, 900 chunks ~ 144 ms |

The Rust table reader already exists and matches ORT at cosine 1.000000000, max
abs diff 5.96e-08: `src/quick/locator.rs` walks the protobuf and dequantises. Reuse
it, do not write a second one.

## 2. Design

Add a third role. Do **not** register potion as `Role::Embedder`: `pick` and
`EGR_EMBEDDER` filter on role, and a model that must never write `vectors.bin`
should be impossible to select as the thing that does. That is exactly the
reasoning already in `registry.rs` for `Role::Judge`.

```rust
pub enum Role { Embedder, Judge, Static }
```

New/changed `ModelSpec` fields, in the existing shape:

| field | value |
|---|---|
| `name` / `cli_name` | `potion-code-16m-v2` / `potion` |
| `role` | `Static` |
| `dim` | 256 |
| `runtimes` | `&[Ort, Burn]` |
| `weights` | Ort -> `model_int8.onnx`; Burn -> same file (the table lives inside it) |
| `ceremony` | a new `Kind::Static`: raw text, no prefixes, **no truncation** |
| `pooling` | a value meaning "the graph pools and normalises; post-processing must not repeat it" |
| `graph` | none (potion declares only `input_ids` + `attention_mask`) |
| `auto_detect` | `false` |

For burn, do not ship a second artifact. Read the uint8 table out of the ONNX at
load with the existing protobuf walker, then dequantise. One identity, one file,
no export step, no hash to keep in sync.

Wire: reuse `Request::Embed` with an explicit `model_id` and `runtime`. The
residency key is already `(model_id, runtime)`, and the request's `model_id` is
already the dispatch key, so no new request variant is needed. If you find you
need one, say why in the commit message.

Index safety: `Request::Embed` for a `Static` model must not be reachable from
`index`. `pick` filters by role, so verify it, and add a test that
`EGR_EMBEDDER=potion` is refused with the same shape as the judge's refusal.

## 3. Phases, each with its own gate

**P1 — daemon can serve potion on ORT.** Registry entry, open fn, ceremony kind,
role filter. Gate: vectors from the daemon equal the client's current vectors
bit-for-bit (or cosine 1.0 with max abs diff <= 1e-6) over the probe corpus and
over `src`. Report the largest delta you saw.

**P2 — `quick` uses it.** Replace the client-side session with a daemon `Embed`
call. Gate: identical ranking on `probe/corpus` (45/48 found, 36/48 top-1 at
shipped flags) and on the 120-query CoREB gate (112/120), same hits, same order.
Report the client's new RSS peak (273 MB today) and the daemon's new steady RSS
(the resident plus its arena).

**P3 — burn flex.** Gather + mean + normalise. Gate: cosine >= 0.999999 against the
ORT arm and identical top-N. Flex is CPU, so label the numbers as CPU numbers. If
u8 tensors are unsupported in burn 0.22.1, dequantise the gathered rows only, not
the whole table: a full f32 table is 65 MB, which breaks the 50 MB residency rule
on CPU (constraint 2). On the GPU the same 65 MB is VRAM and is fine.

**P4 — burn Vulkan.** Same code path, `--features burn-vulkan-full` and
`EGR_BURN_DEVICE=vulkan` from the first run. Assert the announce line says
`vulkan`. Gate: identical to P3 within the same tolerance, and the VRAM delta
reported. Expect launch-bound behaviour: the card was measured at 685 tok/s at
32x128 against 7.2 K at 32x512, so small batches may be slower than CPU here.
That is a finding to report, not a reason to skip the arm.

Stop after any phase whose gate fails and report the numbers.

## 4. Traps that will bite

The tokenizer carries `truncation max_length=512` in its config. It must be
disabled, as `potion.rs` already documents, or 900 chunks silently lose their
tails and the ranking moves for the wrong reason.

The graph multiplies by the attention mask before summing. A Rust or burn
implementation must average real tokens only: bucket by exact length, or apply the
mask. Padding included in the mean is a silent quality loss that looks like a
slightly worse ranker.

The graph already pools and normalises. Pooling it a second time produces vectors
of the right shape and the wrong meaning.

`document_digest` must not change. Stage 1 text is not persisted, so nothing here
belongs in the digest; if you find yourself editing `ceremony.rs`'s digest, stop.

The daemon's `Ping`/`servable` list gates what a client may attach to. A static
model has to appear there for `quick` to find it, and `status --fleet` should show
it with its runtime like any other resident.

## 5. Acceptance

- Vectors and ranking identical to today at every phase gate.
- `status --fleet` lists the static resident with its runtime.
- `EGR_EMBEDDER=potion` refused, `index` unaffected, swap gate untouched.
- Client RSS peak after P2 reported against 273 MB; daemon steady RSS reported.
- Suite green, zero warnings, file caps respected (35,840 B).
- No new dependencies. `models/registry.rs` and `proto.rs` are near the cap;
  check before growing either.

## 6. Rules

Every cargo invocation under the shared lock and sentinel:

```
flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py --ceiling-ram 1700 \
  -- timeout 1800 env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 cargo test --release
```

Never `rustfmt`/`cargo fmt` over the tree (`probe/corpus/**` is the measurement
fixture). Do not stage the untracked `bench/static-compare/`, `bench/coreb-gate/`,
`src/bin/`, or the `bench-tools` hunks. Commit WIP early; one concern per commit.
