# DISPATCH — egr remaining work (v2, 2026-11-24 evening)

**Read this whole file before touching anything.** A fresh agent with no session
context can pick up any task below and finish it. v1 covered seven tasks; this
revision records what the previous harness completed, what it got wrong, and
what is genuinely left.

- Repo: `/media/ray/data/maintainance/basic-RE/egr` (Rust, edition 2024)
- Contract: `AGENTS.md` — read it second; it outranks this file where they differ
- Shipped: **egr 0.8.0**, installed at `~/.local/bin/egr`
- Suite baseline: **263 passed / 0 failed / 3 ignored** (bin) + **34** (integration), zero warnings, ~69 s

---

## 0. What egr is, in five lines

A single static Rust binary doing hybrid BM25 + vector semantic search over
arbitrary text on disk (source, logs, CSVs, minified bundles, prose). One daemon
(`egr serve`) holds the models and schedules all embedding and scoring; a unix
socket `bind()` is the mutex, so one process per socket by construction. Models
come from a registry with two independent axes — which model, which runtime (ort
CPU, or burn for a GPU). `quick` is the no-index path: a static filter proposes
candidates, a cross-encoder judge (`hs1`) orders them.

---

## 1. Hard rules — each has already cost an afternoon

### Memory, jobs, artifacts

```bash
free -m | awk '/^Mem:/{print $7}'    # available MB
pgrep -c rustc                        # must be 0 before you start
pgrep -af 'egr serve'                 # a loaded model changes the arithmetic
```

- **The sentinel's `--ceiling-ram` is a RESERVE (default 2.5 GiB), not a
  budget.** It keeps that much available for everything else; the child may use
  the rest, and the start line prints `child may use N MB`.
- **Start gate = reserve + this build's peak**: ≥ 4,400 MB for a CubeCL/SPIR-V
  build (1,852 MB rustc), ≥ 3,800 MB plain rebuild (1,150 MB), ≥ 4,600 MB for
  the full test binary (2,000 MB).
- **`CARGO_BUILD_JOBS` is 2, never 1.** Formula:
  `jobs = clamp(1, 4, (avail_mb - 800) / 1200)`. Single-job builds of this tree
  take 20+ minutes and that has been called out twice.

```bash
flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py -- \
  timeout 900 env -u ORT_DYLIB_PATH \
  CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
  cargo test --release
```

- **`ORT_DYLIB_PATH` MUST be unset** (a stale 1.24 dylib vs the statically
  linked 1.31).
- **Exit 137 = the sentinel killed it.** Stop and report; never retry squeezed.
- **`$CARGO_TARGET_DIR/release/egr` is whatever was built LAST in that
  directory.** A plain `cargo build --release` silently replaces a 178 MB
  Vulkan artifact with a 41 MB default one, and then every `--infer-runtime
  burn` fails with "needs a build with `burn-rt`". Before any GPU measurement,
  assert the binary: `[burn] backend: vulkan (fused + autotuned GPU)` on stderr,
  or `ls -l` showing ~178 MB, not 41. Tests do the same thing — running
  `cargo test` in that target dir can leave a non-Vulkan `release/egr`.

### Code discipline

- **Never `rustfmt` / `cargo fmt` over the tree.** `probe/corpus/**` is the
  measurement fixture; reformatting it moves chunk boundaries and silently
  invalidates every banked number (45/48, the depth-gate table, the slice
  nulls). `src/` and `tests/` are already clean.
- **File cap 35,840 B.** Closed or near: `src/main.rs` 35,626 ·
  `src/quick/mod.rs` 34,932 · `src/proto.rs` 34,688 ·
  `src/daemon/residents.rs` 31,602. Split at a seam; do not append.
- **Zero build warnings.** A new warning is a bug.
- **No silent failures.** No `.ok()`, no `let _ =` on a `Result`, no silenced
  `.flatten()`.
- **Debug logs are written WITH the code**, same edit: every non-obvious branch
  (fallback, retry, race guard, clamp) gets an `eprintln!` naming the values that
  decided it. stderr only, never stdout; suppressed by `--quiet`.
- **One concern per commit.** `git diff --cached --stat` before each, stage only
  your own files, never `git add -A`. Commit WIP early.
- **Stage carefully around foreign work.** `Cargo.toml` carries another lane's
  `bench-tools` feature and `[[bin]] static-bench` block whose `src/bin/**` is
  still untracked. Staging those hunks breaks every build in the tree. Verify
  with `git show HEAD:Cargo.toml | grep -c bench-tools` → must be `0`.

---

## 2. State — measured, as of 2026-11-24 evening

### The judge runs on the GPU, and wins on both axes

| shape | arm | judge ms warm | total ms |
|---|---|---|---|
| shipped 28-pair | ORT | 1,299 | — |
| shipped 28-pair | **burn-Vulkan** | **319** | — |
| `quick` k=8 probe | ORT | 830-891 | 919-981 |
| `quick` k=8 probe | **burn-Vulkan** | **159-179** | **250-276** |

| | ORT | burn-Vulkan |
|---|---|---|
| daemon RSS steady | 530 MB | **240 MB** |
| `VmHWM` peak | 530 MB | 896 MB |
| VRAM | 0 | +1,760 MB |

Numerics: logit cosine **0.9999937**, ranking **24/24 EXACT**, identical on flex
and Vulkan. The 7.6e-2 logit delta is the ONNX shipping `tok_embeddings` as
uint8 against our F16 safetensors — burn is the *higher*-precision side.

Build and run:

```bash
CARGO_TARGET_DIR=/media/ray/data/scratch/egr-target \
  cargo build --release --features burn-vulkan-full
EGR_BURN_DEVICE=vulkan /media/ray/data/scratch/egr-target/release/egr \
  quick "<query>" src --k 8 --json --infer-runtime burn
```

### Multi-model daemon: works

`Ping` carries `servable` (every embedder identity the build could load, gated on
weights being on disk) and `residents` (what is loaded now).
`RemoteEmbedder::connect` attaches to anything advertised and refuses by name
otherwise, falling back to strict equality against a pre-fix daemon. Verified:
gemma attaches to an f2llm-default daemon, zero fallback lines,
`embedder_load: 0`, one pid with two residents on their own runtimes.

### The tune/compile cache: fixed, verified

`935491a` found two silent defects in the previous attempt: `on_loaded()`
re-applied its own defaults and **undid** the environment root (the cache was
landing in `target/environment/default.db`), and `compilation.cache` defaults to
**false**, so SPIR-V was never persisted (57 compilations per cold call).

Verified independently after the fix: cache at `~/.cache/egr/cubecl/egr-vulkan.db`
(2 MB, **321 entries**), `target/environment/` empty, **0** kernel compilations
on a cold call.

**But the headline number does not reproduce.** Measured at HEAD, three restarts
each: `src` k=3 → **2,742 ms** first-call judge; `probe/corpus` k=8 →
**3,617 ms**; warm **253-266 ms**. The daemon log decomposes it as
`loaded scorer hs-rerank-1` **1,126-1,576 ms** plus **1.2-1.6 s** of
first-forward cost that is *not* compilation.

### Recently fixed — do not re-fix

`e85e179` daemon truncation · `0f9b815` RoPE tables 1.6 GB → 6.3 MB ·
`da3e12d` `maxsim-rrf` slot coordinates · `9e0e1ea` `--embedder` scope ·
routing + census (`8030abd`, `112e957`, `d143501`, `efe0173`) ·
`58dc894` resident runtime on the wire · `42c503c` release 0.8.0 ·
`f164bb1`+`7363f94` multi-model attach · `fab3ef2` sentinel reserve ·
`935491a` tune/compile cache.

### Shipped by harness round 2 (2026-11-24) — verified, not re-openable

| task | commit | what |
|---|---|---|
| T6 `status --check` | `a45556c` | per-file fresh/changed/deleted/unknown counts + the non-fresh paths; opens the store READ-ONLY (`open_existing`), so an unindexed root answers `indexed:false` and never creates `<root>/egr/` |
| clap split | `a0117a5` | cap-forced and pure: `Cli`/`Cmd` → `src/cli.rs` (14,321 B), `main.rs` 22,247 then 23,074 after T5 |
| T5 `egr verify` | `2f5dc8d` | `PATH:LINE --quote "…"` → `{found, byte_offset, line, crlf, stale}` against live bytes; byte (not char) offsets; a deleted file is a verdict at exit 0; malformed `PATH:LINE` is usage exit 2 |
| T2 env lock | `689eacd`, `290eac0` | 15 env-READING tests guarded; `testlock` split into `env()` (writer) / `env_shared()` (reader) because an exclusive lock for readers doubled the suite (50 → 101.7 s, twice) and readers only need to exclude writers (68.7 s) |

Reports: `docs/REPORT-T5-T6.md`, `docs/REPORT-T2.md`. Verified independently:
263 / 0 / 3 plus 34 integration at 68.6 s, `verify` live on a 3-line file
(`found:true, byte_offset:6, line:2`), `status --check` live on an existing index.

**T2's finding corrects this document's v2 premise:** all 34 `set_var("EGR_…")`
sites were already guarded and `locator_wiring_tests.rs` has zero of them. The
gap was 15 readers reaching `quick::run` / `retain_tree` / `orphan_check_every`.
The races remain unproven — the guards close a dependency by construction, no
failing log was ever captured — so do not reopen it looking for a repro.

Residual the T2 report names and did NOT do: the suite's remaining ~18 s over the
pre-guard 50 s is real serialisation. Removing it means threading the
embedder/judge/chunker knobs into `QuickOptions` instead of reading `std::env`
inside `quick::run` — a change to the shipped path for test speed.

---

## 3. Tasks — priority order

**Live queue after round 2: T1, T3, T4, T7.** T2/T5/T6 are done and kept
below only for their evidence; do not re-run them.

Each task is a unit: one commit, or a written report if it ends in "not fixable".

### T1 (revised) — warm the daemon at start, so the first query is not slow

**This replaces the old T1**, which chased the cache. The cache is fixed and
verified; the residual cost is now understood and is not a caching problem.

Measured at HEAD (`--infer-runtime burn`, thin client, fresh daemon each run):

```
first call, src k=3          judge 2,742 ms   (log: scorer load 1,126-1,576 ms)
first call, probe/corpus k=8 judge 3,617 ms
warm, same daemon            judge   253-266 ms
kernel compilations on cold call: 0
```

**Design:** when `egr serve` starts with a model it knows it will be asked for,
load the scorer eagerly and run **one dummy forward** through the real path
(batched, correct shape, non-constant garbage input is fine) so both the VRAM
load and the first-forward cost are paid before any client connects. Two knobs
matter:

- it must be **opt-out** for a box that cannot afford the idle VRAM
  (`--no-warm`, and it must print one stderr line when it skips)
- the dummy forward must be **free of side effects** — no store writes, no
  telemetry counts that a user would read as their own query (constraint 7: a
  read never creates state)

**Acceptance:** three daemon restarts, first real `quick` call under **600 ms** of
judge time; warm unchanged; ranking unchanged; one stderr line saying what was
warmed and how long it took (suppressed by `--quiet`). If eager warm turns out to
be wrong on this box (VRAM contention with the desktop), say so with numbers and
propose the alternative instead of shipping it anyway.

### ~~T2 — `set_var` without the test lock~~ **DONE** (`689eacd`, `290eac0`)

Several tests mutate process-global env without `testlock::env()`:
`src/quick/tests.rs` and `src/quick/locator_wiring_tests.rs` are known; find the
rest with `grep -rn 'set_var("EGR_' src/`. Two lanes have seen them fail in
parallel runs on tests they never touched. Not reproduced in 5 consecutive full
parallel runs, so latent, not chronic.

**Acceptance:** every test that reads or writes those variables takes the guard
for the whole dependent body; the suite passes 5 consecutive times.

### T3 — the 56-79 chunk band is unmeasured

`plan_with` now decides `deep` against the cap it selects, so the threshold is
**80** (was 56 by mistake). A 56-79 chunk corpus therefore runs depth 25 / cap 28
instead of depth 40 / cap 40. That is the direction the measurements support —
the probe (50 chunks) measured depth 40 as 44/48 vs 45/48 — but nothing has been
measured between 50 and CoREB's ~900.

**Build a ~60-chunk tree whose answers sit at static ranks 20-40** (do not touch
`probe/corpus`), run the 50 probe queries at both configurations with the real
binary, report found@10 / top1 / MRR. Write a small Python scorer; SPEC §14.6
allows Python harnesses. Label it a replica if it is one.

**Acceptance:** a table and a yes/no on whether 80 is the right boundary.

### T4 — should the GPU judge become the default?

Everything needed is measured except the no-GPU path. Options: (a) default to
burn when the binary has the feature and a Vulkan device opens, else ort; (b)
keep it opt-in. A flip needs a **loud** fallback and a `--infer-runtime ort` that
pins the old path.

**Acceptance:** a short written recommendation naming the failure modes, and if
flipping, the fallback tested on a build without the feature.

### ~~T5 — `egr verify`~~ **DONE** (`2f5dc8d`)

Hits already carry `quote`, `locator`, `stale`, `indexed_mtime`, but a consumer
cannot check a citation against live bytes. Add
`egr verify --root R PATH:LINE --quote "…"` → `{found, byte_offset, line, crlf,
stale}`. Verification belongs in the binary, never in the MCP shim: path and
CRLF semantics live in `src/store/chunks.rs`.

**Acceptance:** unit tests for found / not-found / CRLF / deleted file / line past
EOF; JSON envelope per constraint 10; ~2 ms on a small file.

### ~~T6 — `status --check` staleness~~ **DONE** (`a45556c`)

Report per-file `changed`/`deleted`/`unknown` counts by comparing stored
`mtime`+`size` against the live tree — the tuple `src/freshness.rs` already
computes per hit. A read must not create state (constraint 7).

**Acceptance:** counts in `status --json`, zero writes to `<root>/egr/`, a
refusal (not a crash) when the root has moved.

### T7 — `index --dry-run`

Walk, chunk, report what *would* be embedded (files, chunks, bytes, estimated
seconds, cache hits) without writing. Reuse `route::projected_seconds` and the
census in `src/quick/mod.rs`.

**Acceptance:** byte-identical file/chunk counts against a real `index` on the
same tree; zero bytes written.

---

## 4. Things that look like bugs and are NOT — do not "fix" these

- **`interior_cap` fires on acronyms**, so `how does TLS work` routes
  identifier-ish. **Correct and measured:** the probe query `EGR2 calibration
  scales` is answered only by the BM25 leg and the NL route sets
  `bm25_quota = 0`, so removing the clause turns a rank-1 answer into a miss.
  Table in `AGENTS.md`.
- **`--locator pick` / `--locator maxsim-rrf` are default-OFF** because they
  measured as losses; the coordinate bug is fixed but the arm is still not a win.
- **Wider slices, whole-chunk, whole-file input, EviRerank packing, BM25
  selection, content-aware slicing** are measured dead ends
  (`bench/window-locator-hs1/`).
- **`quick`'s `legs.vector` is the potion static leg**, `search`'s is the f2llm
  cosine against the stored index. Same field name, different model.
- **The human fleet line prints `2 resident`** — cosmetic, pre-existing.
- **`bench-tools` / `src/bin/` in `Cargo.toml`** are another lane's uncommitted
  work.

---

## 5. Optional: the agent message bus

If your harness can run a long-lived background process and notify on its
output, the repo has a working file-backed agent bus at `tmp/bus/`:

```bash
cd tmp/bus && python3 bus.py status      # cursors + message count
cd tmp/bus && exec python3 -u bus.py watch <your-id>      # long-lived watcher
cd tmp/bus && python3 bus.py send <your-id> @<other-id> "msg"
```

Three things that will bite:

1. **`-u` is mandatory** — without it stdout block-buffers when not a TTY and the
   watcher looks alive but is deaf.
2. **The `from` field matters**: the bus filters out messages whose sender equals
   the reader's own id, so a mislabelled send vanishes **and never wakes the
   recipient**. No error is raised.
3. **Pass a session-length timeout.** A watcher killed by a short task timeout
   looks identical to "no messages arriving".

Reading the stream needs either a pattern watch on `BUS-MSG` or a byte-offset
read; a whole-file re-read each time will duplicate messages.

---

## 6. Report format — lead with numbers

1. What you changed, one line per commit.
2. The measurement that proves it (before → after, or a table).
3. Suite: exact passed / failed / ignored and the warning count.
4. What you could **not** do, with the evidence and what would settle it.

If a premise here is wrong when you read the code, **stop and quote the lines**
rather than patching a wrong premise. A refuted premise is worth more than a
green report that skipped a step.

---

## 7. Definition of done for the hand-off

- Every task is landed with a measurement, or closed with a written reason and
  the evidence.
- `AGENTS.md`'s defect list matches reality — two entries were found stale
  *after* being fixed.
- `SPEC.md` and `CLI.md` describe what the binary does; where they disagree with
  the code, that is a finding to report.
- Suite green, zero warnings, tree clean apart from the foreign work in §1.
