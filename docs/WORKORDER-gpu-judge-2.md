# WORK ORDER — egr GPU judge, round 2

Self-contained. Written for an agent with **no prior session context**: everything
needed is here or in the repo. Read `AGENTS.md` first — it is the contract, and
section "Where things are going" carries the measurements this order builds on.

Repo: `/media/ray/data/maintainance/basic-RE/egr` (Rust, edition 2024).
Binary: `egr`, a hybrid BM25 + vector semantic search tool over arbitrary text on
disk. Ships as one static binary; no daemon required, but `egr serve` is the
normal path and is what most of this concerns.

---

## 0. Hard rules — violating these has cost whole afternoons

- **There is no `bash` tool.** Run everything through `shell`.
- **Never `cargo fmt` / `rustfmt` over the tree.** `probe/corpus/**` is the
  measurement fixture: reformatting it moves chunk boundaries and silently
  invalidates every banked number (45/48, the depth-gate table, the slice
  nulls). `src/` and `tests/` are clean — leave formatting alone entirely.
- **Every cargo invocation goes through the shared lock and the sentinel:**
  ```bash
  flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py \
    --ceiling-ram 1200 --ceiling-vram 7000 -- \
    timeout 900 env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 \
    cargo test --release
  ```
  `ORT_DYLIB_PATH` MUST be unset: it points at a stale 1.24 dylib while the crate
  statically links ORT 1.31.
- **RAM arithmetic, not vibes.** `free -m | awk '/^Mem:/{print $7}'`. One rustc of
  this crate peaks ~1,150 MB; the CubeCL/SPIR-V stack peaks **1,852 MB**; the
  test binary peaks ~2.0 GB; the desktop floor is ~2.2 GB on a 7.6 GB box.
  Below 2,500 MB available, do not start a build — say "build blocked, needs N MB"
  and stop. Exit 137 means the sentinel killed it: stop, do not retry squeezed.
- **Check for other builds and loaded models first:** `pgrep -c rustc` must be 0,
  `pgrep -af 'egr serve'` must be empty.
- **Zero build warnings.** A new warning is a bug.
- **File cap 35,840 B.** `src/main.rs` is at 35,626 B (214 B headroom) and
  `src/quick/mod.rs` at 34,932 B (908 B) — both effectively closed. Do not add
  code to them; split at a natural seam instead.
- **No silent failures.** No `.ok()`, no `let _ =` on a `Result`, no silenced
  `.flatten()`. Every non-obvious branch (fallback, retry, race guard, clamp)
  ships its `eprintln!` in the SAME edit, naming the values that decided it.
  stderr only, never stdout (stdout is the JSON contract), suppressed by `--quiet`.
- **One concern per commit.** Stage only your own files; run
  `git diff --cached --stat` before committing and confirm every path is yours.
  Never `git add -A`. Commit WIP early — lanes on this project have died mid-flight.

---

## 1. Current state (verified 2026-11-24)

The judge `hs1` (a ModernBERT cross-encoder, `models/hs-rerank-1/`) now runs on
**burn + Vulkan**, daemon-served, and beats ORT on both axes:

| arm | judge ms (warm) | query total ms | daemon RSS | VRAM |
|---|---|---|---|---|
| ORT (previous default) | 1,516-1,615 | 1,865-1,961 | **585 MB** | 0 |
| burn-Vulkan | **274-286** | **619-637** | **253 MB** | +1.76 GB |

Identical ranking across 8 hits; logit deltas up to 7.6e-2 are the artifact
(the ONNX ships `tok_embeddings` as uint8 with scale 0.003405 / zero-point 113;
our safetensors is F16, so burn is the higher-precision side). Numerics gate:
logit cosine **0.9999937**, ranking **24/24 exact**, on both flex and Vulkan.

Relevant commits: `5b5318d` (the port), `b33c0a7` (finite attention floor + gate),
`fe2fc1a` (arena trim), `cf650b6` (weights fetched + `PROVENANCE.md`),
`899ea46` (missing-artifact refusal), `40683dd` (the measurements above).

Build/run:

```bash
# GPU arm (one-time ~10-15 min; the SPIR-V stack is cached afterwards)
CARGO_TARGET_DIR=/media/ray/data/scratch/egr-target \
  cargo build --release --features burn-vulkan-full
# run it
EGR_BURN_DEVICE=vulkan /media/ray/data/scratch/egr-target/release/egr \
  quick "<query>" src --k 8 --json --infer-runtime burn
```

The device must announce `[burn] backend: vulkan (fused + autotuned GPU)`.
A silent flex fallback makes every number worthless — assert the line.

---

## TASK A — a second model can never attach to the daemon (highest value)

### Symptom, reproduced

With an `f2llm` daemon already running, ask for the *other* embedder:

```bash
egr serve --idle 300 &                       # default embedder = f2llm
EGR_BURN_DEVICE=vulkan target/release/egr quick "..." src --json \
  --judge embedder --embedder gemma
```

prints, on stderr:

```
daemon: socket /run/user/1000/egr/daemon.sock serves model 'f2llm-80m-q8:…',
        not 'gemma-2-q8:…' — starting one
daemon unavailable, running in-process: … did not come up
```

and then loads gemma **in-process, paying 2,428 ms** of model load the daemon
exists to eliminate. The spawn cannot succeed because `bind()` is the mutex
(a second daemon on the same socket exits `EADDRINUSE`).

### Root cause — two single-model assumptions left over from before the daemon
### became multi-model

1. `src/daemon/server.rs:293-303` — `Request::Ping` answers
   `model_id: cfg.model_id`, the daemon's own **configured default**, plus a
   single `dim`. It has no notion of the residents table.
2. `src/remote/embed.rs:112-122` — `RemoteEmbedder::connect` requires
   `theirs == model_id`, i.e. equality with that single value. So any model that
   is not the daemon's default is refused before a request is ever sent.

`Residents` (`src/daemon/residents.rs:131-133`) is already keyed
`(model_id, RuntimeKind)` for both embedders and scorers, and the **scorer**
path proves the intended design works: `RemoteScorer::open` (`src/remote/score.rs`)
does not ping at all, and the scorer-side `Ping` equality check does not exist —
which is why `hs1` on burn attaches to an f2llm-default daemon today.

### What to build

Make the embedder path as capable as the scorer path, without weakening the swap
gate.

- `Ping` should report what the daemon can serve — the residents it holds, and
  ideally the model ids it is *able* to load (the registry is static). Keep the
  existing fields for compatibility with the fleet/status readers; this is
  additive.
- `RemoteEmbedder::connect` should accept when the daemon **can serve** the
  requested `(model_id, dim)`, not only when it already holds it as its default.
  The request already carries `model_id`, and `Residents` keys on it, so a
  mismatched attach cannot write the wrong vector into anything.
- **Do not weaken the index swap gate.** `index` refuses to mix vectors from two
  models by comparing the *store's recorded* `model_id` — that check lives on
  the client side and must keep failing loudly. A genuinely different model must
  still be refused where it matters; what must stop is refusing a model the
  daemon could simply load.

### Acceptance

1. With an f2llm daemon running, `--judge embedder --embedder gemma` **attaches**
   (no "starting one", no in-process fallback line) and reports
   `embedder_load: 0` on the second call.
2. `egr status --fleet` shows **two residents** (`f2llm` and `gemma`) in one
   process, with its RSS reported.
3. `index` with a mismatched model still refuses, with the same message as today.
   There is a test for this shape — find it, do not weaken it.
4. Full suite green: `253 + 34` tests pass, 0 failed, 3 ignored, zero warnings.

### Pitfalls

- `Ping` is also consumed by `status`, `status --fleet`, `stop`, `stop --all` and
  the stale-socket age gate (`src/daemon/stale.rs`). Adding fields is safe;
  changing the meaning of `model_id` is not — `stop --all` and the human status
  line still print it.
- A daemon started with an explicit `--socket` outside the default dirs is not
  listed by `--fleet` (documented limitation, not your bug).
- Tests that mutate `EGR_EMBEDDER` / `EGR_NO_DAEMON` / `EGR_SOCKET` must hold
  `testlock::env()` (`src/testlock.rs`). Several existing tests call
  `set_var` bare and can flake in parallel runs; if you touch one, add the guard
  rather than removing the test.

---

## TASK B — the GPU judge pays 14.9 s on the first call per daemon start

### Symptom, measured

```
run 1 (cold daemon): judge_ms = 14,899   total = 15.5 s
run 2..4 (warm):     judge_ms = 274-286  total = 0.62-0.64 s
```

Warm is fine. The first call after `egr serve` starts eats ~15 s of silence.
Almost certainly the cubecl autotuner measuring this card's optimal tile sizes
per shape — the four-arm A/B on a different model (gemma) attributed +89% of the
GPU throughput gain to autotune, so it is doing real work, once.

### What to do — attribute first, then fix

**Do not assume the mechanism.** An earlier note in this project claimed
`burn-wgpu`'s `persistence` feature caches tuned kernels; reading
`~/.cargo/registry/src/*/burn-cubecl-0.22.1/src/` suggests `persistence` there
means *persistent memory allocations* (`memory_persistent`,
`memory_persistent_allocations`), which is a different thing. Verify against the
pinned 0.22.1 registry sources — not the 0.23-dev clone in
`bench/runtime-docs/tracel-ai_burn`, which has a different layout — and record
which mechanism is real before changing anything.

Candidate fixes, in order of preference:

1. a real on-disk tune cache, so tuning happens once per (device, shape) rather
   than per process;
2. if none exists, **warm the tuner at daemon start** for the shapes this model
   actually sees, so the cost lands where the user is not waiting on a query;
3. if neither is possible, say so — with the measured cost — rather than leaving
   it unexplained.

### Acceptance

- Second and subsequent daemon starts: first `quick` call **under 1 s** of judge
  time, i.e. indistinguishable from warm.
- Steady state unchanged (274-286 ms) and ranking unchanged.
- Whatever you do must be visible: one stderr line naming whether the tune cache
  was hit or built, suppressed by `--quiet`.

---

## TASK C (optional) — turn the speed attribution into measurement

The claim "the GPU is 5.9× faster because it is bandwidth-bound" is currently
inference, supported by the card's ~224-256 GB/s against dual-channel DDR4's
~51 GB/s and by the fact that f32 beat ORT's uint8 table. The `Cargo.toml`
already carries the four arms to decompose it:

```
burn-vulkan              baseline (no fusion, no autotune)
burn-vulkan-fused        fusion only
burn-vulkan-autotuned    autotune only
burn-vulkan-full         both
```

Run the hs1 logit gate on each and report judge ms per arm, plus one `burn-rt`
(flex, f32) run to separate "device" from "precision". Four builds off a warm
cache, roughly ten minutes of gate runs. This converts an argument into a table.

---

## 2. Facts you must NOT re-derive

- `models/hs-rerank-1/model.safetensors` — 227,593,826 B, sha256
  `4a3b0d9a505dd9fe810bfa411e23a45c33d6c6d5801e1b680f390edea7db2782`, **54
  tensors, all F16**. `models/hs-rerank-1/PROVENANCE.md` has the full header dump:
  fused `attn.Wqkv` [1152,384], fused `mlp.Wi` [2304,384], no position tensor
  (`sans_pos`), no body biases, 86% of the bytes in a 256000×384 lookup table.
- hs1 shape: 8 layers, hidden 384, 6 heads × 64, full attention on layers 0/3/6
  and ±64 window elsewhere, RoPE theta 160000, CLS pooling, one logit per pair.
- `src/infer/safetensors.rs` sizes F16 at 2 bytes but `read_f32` converts only
  BF16 and F32 — the F16 decode was added for this work; BF16's bit shift does
  not generalise to F16 (exponent rebias, subnormals).
- A scorer's numerics gate is **logits**, not vectors: cosine, exact ranking
  agreement, max absolute delta. `numerics::GATE_MIN_COSINE` compares embeddings.
- The GPU is an RX 580 (Polaris, gfx803): Vulkan compute works, **no fp16/bf16
  compute**, no DP4A. fp32 math, always. `shaderFloat16 = false`.
- VRAM cost is ~455 MB of f32 weights (113.8M × 4 B, no mmap across PCIe) plus
  ~1.3 GB of cubecl Adaptive pool holding peak-sized pages.

## 3. Things that look like bugs and are NOT

- `src/quick/route.rs`'s `interior_cap` fires on acronyms, so `how does TLS work`
  routes identifier-ish. **That is correct and measured**: the probe query
  `EGR2 calibration scales` is answered only by the BM25 leg and the NL route
  sets `bm25_quota = 0`, so removing the clause turns a rank-1 answer into a
  miss. Do not "fix" it. See AGENTS.md for the table.
- `--locator maxsim-rrf` and `--locator pick` are default-OFF and were measured
  as losses. Do not re-litigate them.
- Wider slices, whole-chunk, whole-file input, packing and content-aware slicing
  are all measured dead ends. Evidence in `bench/window-locator-hs1/`.
- `bench-tools`, `[[bin]] static-bench` and `src/bin/` in `Cargo.toml` are
  another lane's uncommitted work. Leave them alone and do not stage them.

---

## 4. Report format

Lead with numbers, not narrative:

1. What you changed, one line per commit.
2. Task A: the attach proof (stderr showing no fallback), `status --fleet` with
   two residents, and the swap-gate test still passing.
3. Task B: cold vs warm judge ms before and after, three runs each.
4. Suite result: exact passed / failed / ignored counts and the warning count.
5. Anything you could not do, with the reason and the evidence.

If a premise above turns out to be wrong when you read the code, **stop and
report the exact lines** instead of patching a wrong premise. A refuted premise
is worth more than a green report that skipped a step.
