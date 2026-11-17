# AGENTS.md — working on egr

Read this before touching code. It is short on purpose; the long-form contract is
`SPEC.md` (architecture) and `CLI.md` (user/agent surface).

## What egr is

`egr` — "embedding grep". Hybrid BM25 + vector semantic search over **arbitrary
text on disk**: source, prose, logs, CSVs, minified bundles. Two backends:
`f2llm-80m-q8` (default, speed) and `gemma-2-q8` (quality). Shipped as one static
Rust binary; an MCP wrapper lives in `../egr-mcp/`.

## Non-negotiable constraints

Violating these is a design regression, not a trade-off. Each has a reason in
`SPEC.md §2` — challenge the reason with evidence, never with preference.

1. **One daemon, and it owns the models.** `egr serve` is the single
   long-lived process. Its whole job is to hold the embedding session(s) and
   **schedule** incoming queries: it decides order, concurrency, and batching —
   nothing above it does. Clients (`search`, `index`, `quick`) connect; if no
   daemon is listening they spawn one and, if that fails, fall back to
   in-process. The daemon may never make the tool less reliable than in-process.
   **Never more than one daemon per `model_id`.** The unix-socket `bind()` is
   the mutex — a second `serve` on the same socket exits `EADDRINUSE`, no lock
   file, no PID check. A second daemon is allowed only with a distinct
   `model_id` or an explicit `--socket` override, i.e. never by accident.
   One edge, fixed 2026-11-15: `EADDRINUSE` alone is not the whole mutex —
   a refused connect on a fresh node used to read as "stale corpse" and got
   unlinked, but refused is also the answer while a starter sits between
   bind and listen, so under load a second serve could steal the path
   (observed once: two listeners, same path, distinct inodes, ~875 MB
   orphaned). Now a refused node younger than 2 s is presumed STARTING and
   never unlinked (see `src/daemon/stale.rs`), and a daemon that loses its
   node to an unlink anyway logs loudly and self-exits instead of squatting.

   Scheduling defaults, measured on 6 cores: **one session, one serial queue,
   all cores per call**. Concurrency is *anti*-optimization here — two
   simultaneous queries measured **0.76× throughput** (slower) and +131 MB RSS,
   because each call already saturates the cores and allocates its own
   activation arena. Batching separate requests into one call measured **0.58×**
   (worse) from padding waste. Do not "improve" this with a thread pool or a
   batcher without new measurements.

   Implemented in v0.5.3 (`src/daemon/`, `src/remote.rs`). Two rules that are
   easy to break and expensive to debug:
   - **Ceremony has one definition** (`src/ceremony.rs`). The §9.1 cache key is
     the blake3 of the *embedded* string, so a daemon that decorated text
     itself would silently miss the cache on every run (or, worse, key a
     different vector under one slot). The client decorates; the daemon only
     tokenizes and runs the session.
   - **A daemon request never touches the listener's loop more than once per
     connection**, and control ops never enter the embed queue.

   Reason for the reversal: a cold invocation pays **578 ms** of model load
   (session 329 + tokenizer 248) — 98.8% of a small-corpus search — while a warm
   run is **6.7 ms**. A daemon makes that 578 ms a one-time cost and makes RSS
   **constant** instead of multiplicative: 10 parallel in-process searches are
   10 × ~250 MB; one daemon holding one session is ~290 MB however many callers
   arrive. That bounded-RAM property is the point, not reduced peak RSS.
2. **mmap is the only in-memory copy of vectors.** Never load the corpus into RAM.
3. **Exact brute-force scan, no ANN.** Below ~10M vectors an index is slower,
   fatter, and more code.
4. **No AST / no tree-sitter.** That is precisely why minified and generated text
   work. Do not "fix" the chunker with parsing.
5. **Model swap is a hard gate**, keyed on the hashed `model_id` (weights +
   tokenizer). Never mix vectors from two models.
6. **No silent failures.** No `.ok()`, no `let _ =` on a `Result`, no silenced
   `.flatten()`. Propagate, or count-and-name in telemetry.
7. **A read never creates state.** `search`/`status`/`drop` must not create
   `<root>/egr/`. Fail in ~2 ms instead.
8. **Destructive intent must be unambiguous.** `drop` with neither a path nor
   `--all`, or with both, is an error. Never guess.
9. **Empty/whitespace query is an error.** Returning arbitrary hits with a
   confident score is the worst failure shape.
10. **Every failure in `--json` mode is one JSON object on stdout** with
    `message` and an actionable `hint`. Exit 1 = command failure, 2 = usage.

## Hard rules for this repo

- **Hard cap 35 KB per source file; aim ~30 KB average.** A file may sit between
  30 and 35 KB when the split would be artificial, but nothing may grow past 35.
  Split at a natural seam, only from a stable fully-tested state, one file per
  commit, public API unchanged (`pub use` re-exports). A test edit during a pure
  split means the seam is wrong.
- **Zero build warnings.** `cargo build` must be clean; treat a new warning as a
  bug.
- **No new dependencies without justification** in the commit message. The
  dependency graph is deliberately small. The daemon added none: std sockets,
  std threads, `std::process::Command`, and a hand-rolled JSON reader in
  `proto.rs` (there is still no `serde_json`).
- **Tests must pass.** `cargo test --release` — currently 101 passing, 1 ignored
  (the gemma artifact gate).
- **Arm every command with a suitable timeout.** A hung process looks identical
  to a working one from inside the lane — cargo tests do not time out on their
  own, and "running for over 60 seconds" warnings go to a log nobody reads.
  Full test suite: `timeout 600 env -u ORT_DYLIB_PATH cargo test --release`.
  Single daemon/socket test: `timeout 90`. Anything that spawns `egr serve`,
  waits on a socket, or reads a pipe gets an explicit bound. A lane that burns
  hours on a wedged suite is a timeout that was never armed — the fix is to arm
  it, and to kill and diagnose any run whose log stops advancing rather than
  wait on it.
- **Comment the *why*, cite the spec section, and record measurements.** A
  comment that restates the code is noise; a comment that records "measured 4.2×
  faster, here is how" prevents a future regression.

## Rust practices

- **Best practices, concise.** Follow idiomatic Rust: `Result` + `?` over
  `unwrap` in non-test code, `clippy`-clean shapes, no `pub` wider than the
  module needs, `#[derive]` over hand-rolled impls where it reads the same.
  Prefer the standard-library answer over a new dependency (see dependency
  rule above) — but when a problem is genuinely easier with a macro
  (`macro_rules!`), use the macro; there is no rule against macros here,
  only against silent failure.
- **Development language is not locked to Rust.** Rust owns everything the
  shipped binary executes (the single static binary is the contract); Python
  owns build-time tooling and harnesses that drive `egr --json` (rule in
  SPEC.md §14.6). Prototypes may use whatever is fastest. Do not translate
  working tooling between languages for ideology — but anything the shipped
  path executes must land in Rust before it ships.
- **Debug logs are written WITH the code, not after.** When you write a
  non-obvious branch, a fallback, a retry, a race guard, a clamp — put the
  `eprintln!`/warning line in the same edit, naming what happened and the
  values that decided it. Never come back later to "add logging"; a lane
  that ships a silent branch and promises logs later is shipping an
  unobservable branch. Debug output goes to **stderr**, never stdout (stdout
  is the JSON contract, constraint #10), and is suppressed by `--quiet`.
  Noise check: a log that fires on every hit is telemetry and belongs in the
  JSON; a log that fires on the weird path is a debug log and belongs in the
  code.

## Build & test

```bash
cd /media/ray/data/maintainance/basic-RE/egr
env -u ORT_DYLIB_PATH cargo build --release   # ORT_DYLIB_PATH MUST be unset
env -u ORT_DYLIB_PATH cargo test --release
```

`ORT_DYLIB_PATH` points at a stale 1.24 dylib on this machine; the crate
statically links ORT 1.31 and fails to link against the dynamic one. Always
unset it.

**Do not run `probe/run.sh`** unless asked: it indexes the probe corpus once per
backend (3×) and pins all six cores for minutes. It is the model gate, not a
unit test.

## Layout

```
src/main.rs      CLI (clap) + dispatch            <- will be split, see below
src/config.rs    three-tier settings (file/env/flag)
src/chunker.rs   text -> chunks (line-aligned, char-capped, optional overlap)
src/embedder.rs  Embedder trait, backend selection, artifact identity/integrity
src/f2llm.rs     F2LLM-80M backend (Qwen3, last-token pooling)
src/store/       SQLite + FTS5 + EGR2 vector file + embedding cache
src/search.rs    vector scan, BM25 leg, weighted RRF fusion
src/ceremony.rs  the ONE definition of query/document input text (client+backend)
src/backend.rs   search/index backend choice: daemon (remote) or in-process
src/remote.rs    daemon client: identity without a load, connect/spawn, fallback
src/proto.rs     wire format: length-prefixed JSON + a small hand-rolled parser
src/daemon/      `egr serve`: socket path, bind/accept, the serial embed worker
probe/           model gate: corpus + queries.tsv + run.sh
models/          gitignored weights; SHA256SUMS is tracked
```

## The data model in one paragraph

SQLite (`<root>/egr/index.db`) holds chunk text, metadata and an FTS5 index.
Vectors live in `<root>/egr/vectors.bin` — an EGR2 header, per-dim int8
calibration scales, an explicit rowid map, then int8 rows. The rowid map is
inside the file on purpose: DB and vectors are one artifact and cannot drift.
`chunk_vectors(key, model_id, dim, vec)` caches embeddings by the blake3 of the
**exact string handed to the embedder** (ceremony applied), so only changed
chunks are re-embedded — and a model or ceremony change invalidates everything,
by design.

## Probe and benchmark harness discipline

Every rule below was paid for by a real failure on this project.

- **Dry-run a harness on ONE input before launching it over the full set.**
  Both quick-sweep launch failures (a wrong `cd` depth, a heredoc-stdin
  conflict) and the worst one — 300 runs reading the wrong TSV column, i.e.
  `egr quick "semantic"` fifty times per setting — would have been caught by
  a single run whose output was actually looked at. "It terminated" is not
  "it worked"; inspect one result record before the loop starts.
- **Never discard a driven process's stderr.** `2>/dev/null` on a harness is
  how a Rust panic (exit 101) reads as silent success. Log stderr to a file,
  check per-run exit codes, and don't use `set -e` in the driver — one failed
  query should be recorded as a failure, not kill the sweep invisibly.
- **Heredocs eat stdin.** `python3 - <<EOF` inside a pipeline starves the
  pipe. Put the parser in a real file next to the harness.
- **Bash heredocs eat stdin** is the small version of a general rule: drivers
  that glue processes together (pipes, TSV column reads, tmp-file handoffs)
  deserve a sanity check in the script itself — e.g. assert the first parsed
  record contains a plausible query, and exit early if it doesn't.
- **Verify input schemas, don't assume them.** `probe/queries.tsv` is
  `stratum, category, query, expected_path` — three harness bugs traced to
  reading it as `query, category, expected`. When a harness reads a file,
  print the first parsed row before the first real run.
- **Test every model from ITS OWN best-compatible environment first, then
  narrow.** Read the author's README/config for the blessed runtime, the
  recommended export variant, the model's native max context, ceremony, and
  its own knobs — and run the first gate with THOSE. Only then narrow toward
  egr's shipped environment (shared runtime, egr truncation/attention
  budget), one knob at a time, recording what each step costs. Never inherit
  another model's knobs by default: the bekko gate truncated an 8192-ctx
  model to f2llm's 2048 limit for no author-sanctioned reason (2026-11-16;
  the census showed only 2.2% of CoREB docs exceeded 2048 so the verdict
  survived, but the door was open and cost a re-test lane). Every model gate
  ships a "best-env" column next to the "egr-env" column so a loss is
  attributable to the model, not the harness.

## Process-rule propagation

`ctx_memory`-pinned rules do NOT travel to cold-start subagents — AGENTS.md
is the only file every lane reads. Critical process rules belong in AGENTS.md
so they can't be silently dropped by a future lane. Staging is the clearest
instance: benchmark/probe artifacts must be copied into `bench/` in the repo
**immediately after the run that produced them finishes** — `/tmp` gets
wiped on reboot and has already destroyed hours of measurements once. Same
rule for scripts: `/tmp` scratch is for disposable intermediates only;
anything whose numbers get cited survives in `bench/`.



Every lane (fixer/explorer/oracle) starts cold. This section is the shared
context that used to live only in dispatcher briefs. Read it first; it is
cheaper than rediscovering any of it. **Snapshots below are dated — verify
before trusting a stale one.**

**The box.** i5-12400F, **6 physical cores / 12 threads** (`nproc` says 12;
the model plateau is ~6 intra-op threads), ~7.6 GB RAM shared with a desktop,
AMD RX 580 GPU (no ROCm — CPU inference only). **No AVX-512; has AVX2 +
AVX-VNNI.**

**OOM discipline (this box has OOMed repeatedly — non-negotiable):**

**The intent, stated once and plainly.** This machine is not a build server.
It is 7,791 MB, it is somebody's actual desktop, and it is being used while we
work on it. A browser is open, an editor is open, the session running you is
one of the things that will die. When this box runs out of memory the kernel
does not kill the wasteful process — it kills whatever looks cheapest, and that
has meant the editor, the browser, and the agent session mid-sentence.

So the rule is not "check free -m". The rule is: **you are a guest here, and
you do not get to be the reason this machine falls over.** Everything below is
how you discharge that, not the definition of it. If a number here is wrong and
you can see the box is struggling, the number is wrong — stop the work.

Every OOM on this box has come from the same act: running several heavy things
at once without adding up what they cost, or trusting a memory reading instead
of looking at what was actually executing. Not once was it a single process
that was simply too big — it was always the combination nobody totalled.

### How to discharge it — before every build and every model load

```bash
free -m | awk '/^Mem:/{print "avail", $7, "MB"}'
ps aux --sort=-rss | head -8          # who is already here
pgrep -c rustc; pgrep -c -f 'egr |check-burn|gemma-bench'
```

Two questions, and **a no to either means you do not start**:

**1. Does the sum of what would then be running fit?** Concurrency is allowed —
two or three managed things at once is normal and often right. What is not
allowed is being wrong about how much they cost together. Heavy = a rustc/cargo
build (~1-1.9 GB each), a model load (~1.1 GB), a probe run. Two rustcs are
fine if the arithmetic fits and nothing else is resident; a build beside a
loaded model is usually not. **`rustc > 1` is not a rule — it is a prompt to do
the sum.** The only hard stops are: total predicted peak must fit in `avail`
minus ~1,000 MB for the desktop, and if something is already misbehaving (load
average climbing, swapping, a lane's process growing without bound), do not add
to it. If a thing running belongs to the user or another lane, treat it as
non-negotiable load — do not decide your work is more important.

**2. Is there room for this process's measured peak, on top of the desktop?**
Use the real peaks below, not a guess, and add a 1,000 MB floor for the desktop
the user is actively using.

| Heavy thing | Measured peak |
|---|---|
| one rustc, CubeCL/SPIR-V (`pliron_spirv`) | **1,852 MB** (measured 2026-11-17, jobs=1 from-scratch; the older 2.6 GB figure in this file was a colder, less-constrained build) |
| one rustc, `egr` crate itself | ~1,150 MB |
| gemma-2 text tower load (542 MB bf16 → f32 host-side) | **~1,080 MB VmHWM** at 32x160, RSS 414 MB at rest |
| gemma-2 in VRAM | 2,784 MB at 32x160, 5.5 GB at 32x640 (shared 8 GB card that also drives the desktop) |
| the desktop floor (opencode serve 830 + aft 750 + opencode 320 + node 320) | **~2,200 MB** — this is not freeable and is not yours |

`cargo`/`rustc` may take **25–30% of total (1,950–2,340 MB) when it is the only
heavy process** — that is within budget and is not a reason to abort a build.
It is *not* a per-process allowance you may multiply. The 12%-looking rustc that
scared a lane on 2026-11-17 was simply idle-phase compilation; it grew to 1.1 GB
when it got to `egr`.

### The four ways this has actually gone wrong

1. **Running things in parallel without doing the arithmetic.** Two rustcs and a
   loaded model is ~4.2 GB before the desktop's 2.2 GB, on a 7.8 GB box — that
   is the OOM. The mistake was never "two processes"; it was never adding them
   up. Parallel builds are fine; unaccounted-for parallel builds are not.
2. **Starting too soon after boot or after another run.** Give the desktop
   30-60 s to settle; `uptime` load average above ~2 with nothing of ours
   running means something is still starting. A build launched 3 minutes after
   reboot died this box on 2026-11-17.
3. **A `nohup`'d or orphaned build nobody was watching.** If a lane is killed
   mid-build, its child can survive and keep compiling. Check `pgrep -f cargo`
   after any lane death, and never `nohup` a build without a log file and a
   named owner.
4. **A padded batch with a long chunk** — see `EGR_ATTENTION_UNITS` below. Rare
   for builds, the normal shape for probes.

### Build flags that are not optional

`CARGO_BUILD_JOBS=1`, `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_DEBUG=0`,
and `CARGO_TARGET_DIR=/media/ray/data/scratch/<name>` — root disk sits at ~97%
full (1.1 GB free) and a build there dies mid-link, leaving a broken target dir.
Feature-gate any backend you are not measuring: a flex-only default build never
compiles the SPIR-V stack at all.

**A second OOM at jobs=1 is a wall to report, not a retry.** Exit 137, a killed
child, or the session dying without a result is a STOP-AND-REPORT — never a
silent retry.

### During the run

Arm every command with a timeout; a wedged process looks identical to a working
one. Kill and diagnose anything whose log stops advancing for 2 minutes.
Re-check `free -m` between sequential heavy steps, not once at the start — a
reading from two minutes ago says nothing about a compile that is mid-flight.

- **One model session per process.** Never fp32+int8 or two models together.
- **Check the process table, not only memory.** The box idles ~2.2 GB from its
  ceiling; a model lane that trusts `free -h` alone can still OOM because the
  harness lands on top of an already-tight floor.
- Bucketed batch, capped `batch × seq²` — see `EGR_ATTENTION_UNITS`. This is
  the rule the ettin probe learned the hard way (`bundle.min.js` as one
  60k-char chunk → 28.6 GB arena request). Any probe that tokenizes real files
  must cap input length before batch, not after.

**Environment traps:**
- `env -u ORT_DYLIB_PATH` for every cargo/python command. A stale 1.24 ORT
  dylib is exported; egr statically links ORT 1.31 and misbehaves against it.
- Toolchain: rustc **1.100.0** (updated from 1.95.0 on 2026-11-15 via `rustup update`).
- `/tmp/opencode/` is the approved scratch space (pre-created). Repo-local
  scratch dies with the repo; use /tmp/opencode for probes.
- **Do not run `probe/run.sh`** unless asked — it pins all six cores for
  minutes (3 backends × full corpus).

**Python environments (2026-11-13 snapshot):**
- System `python3`: **onnxruntime 1.27.0 + numpy 2.5.0** — the ONNX inference
  path for probes (ORT is the same engine egr links; version skew 1.27 vs 1.31
  exists but does not change measurement shape).
- `/tmp/opencode/ettin-probe/venv/` — python 3.12, system-site-packages
  (+ onnxruntime, tokenizers 0.23). Created for the ettin probe.
- No permanent torch env on this box. If a job needs torch for **export
  only**, create a venv and install `torch --index-url
  https://download.pytorch.org/whl/cpu` (CPU wheel ~176 MB, NOT the CUDA
  multi-GB wheel). Torch numbers are never the shipped-path number.
- `../egr-mcp/.venv` — fastmcp 4.1.7 (the MCP wrapper's env; version matters:
  fastmcp 2.x/4.x APIs differ).

**Probe corpus** (`probe/`): 39 files across source/prose/ops/data/logs +
`queries.tsv` (4 columns: `stratum, category, query, expected_path` — the
correct order; an older version of this line said query-first and cost three
harness bugs) and `run.sh`.
The queries are written against this corpus — for any retrieval-quality probe,
use these queries and these files, or state why you did not.

**Keep this section current.** When a probe creates a venv, finds a new trap,
or measures a box constant, add it here (dated). This is the only file that
travels to every lane.

## Working agreements

- **Read before writing.** `SPEC.md` §9 lists known gaps; do not "discover" one
  and fix it in a vacuum — it may be deliberate.
- **Measure, then claim.** Every performance or quality statement in a commit
  message needs a number from a real run on this machine, with the command that
  produced it.
- **Report contradictions.** If the code and `SPEC.md` disagree, that is a
  finding — say so instead of silently following one.
- **Keep `SPEC.md` and `CLI.md` true.** They are the contract; stale docs are a
  bug of the same severity as stale code.
- **One concern per commit.** A refactor and a behaviour change in the same
  commit cannot be audited.
- **Never index the repo's own `reference/` tree** unless you mean to (1.3 MB of
  vendored docs, minutes of work).

## Where things are going

- `store.rs` (62 KB) and `main.rs` (53 KB) break the 35 KB hard cap and are next
  on the split list, in that order. `embedder.rs` (33 KB) is legal but above the
  30 KB average; split it opportunistically.
- Open design work: sharded vector index (rewrite one shard per changed file
  instead of all of `vectors.bin`), staleness reporting (`indexed_at` +
  `status --check`), and `index --dry-run`.


## Cloned Dependency Source

Read-only dependency source repositories are available under
`.slim/clonedeps/repos/` for inspection. Do not edit these clones.

- `.slim/clonedeps/repos/huggingface__candle/` — `huggingface/candle` at
  `cfcbd718` (main, 2026-11-01, shallow); pure-Rust ML runtime being evaluated
  as a low-RAM int4/GGUF inference path (keep weights 4-bit in RAM, unpack
  per-tile at compute) — the candidate to run embeddinggemma-2-class models
  inside egr's single static binary without a runtime guest.
