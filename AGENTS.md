# AGENTS.md — working on egr

Read this before touching code. Architecture is `SPEC.md`; the user/agent surface
is `CLI.md`.

## What egr is

`egr` — "embedding grep". Hybrid BM25 + vector semantic search over **arbitrary
text on disk**: source, prose, logs, CSVs, minified bundles.

**There is NO single-binary requirement, and there will not be one** (Ray,
2026-11-25). Multiple artifacts are expected: a thin front end, a Rust library
or extension for the logic, and a daemon that holds the runtimes. Optimise the
edit-compile loop over the packaging story; a 302 s rebuild for a one-line change
is the cost that mattered and the artifact count was never worth it.
An MCP wrapper (FastMCP over stdio) lives in `egr-mcp/` and is a thin subprocess
shim over `egr --json`.

**The target shape is Python-first: a Python tool with a Rust inference daemon.**
(Ray, 2026-11-25, in these words: "move everything to Python, keep only what
really has to be in Rust.") Today the tree is still Rust-heavy; it is being ported
layer by layer against the current binary as the oracle, and the order plus the
gates are in `docs/MIGRATION-PYTHON.md`. Do not add new non-inference code in
Rust. Do not propose a Rust rewrite of something that already works; do not defend
a language choice on principle.

Why: build time, not taste. A one-file edit costs **302 s** under the shipped
`--release` profile (thin LTO over a 178 MB binary) and **4.8 s** for `cargo
check`. Every hour of work pays that. The Rust daemon keeps the models and
changes rarely; everything else should be Python, where a change costs nothing.

What Rust keeps, and nothing else: model load and forward passes (ort, burn,
cubecl), the daemon that holds them, the wire protocol, and — only if measured
necessary — a vector-scan kernel exposed through PyO3.

Models come from a **registry** (`crates/egr-core/src/models/registry.rs`) with
two independent axes: which model (`f2llm-80m-q8` default, `gemma-2-q8` quality)
and which runtime (`ort`, or `burn`, which is a plain dependency of `egr-gpu` now,
not a feature). Adding a model is one table entry. The runtime is deliberately
**not** part of `model_id` and no longer part of the socket path either; the
residency key `(model_id, runtime)` is what keeps runtimes apart — see constraint 1.

## Writing for Ray

Applies to chat replies, reports, commit messages and dispatch briefs. Code
comments are covered by the terse rule under Rust practices.

**Shape.** Answer first, then the reason. For a decision, use this skeleton:

- a plain-English restatement of the problem, assuming the reader has not read
  the code today
- why it is like this
- the options, each with its cost in numbers, worst case included
- a bottom line of one or two sentences, ending in the actual question

**Gloss jargon once, in the sentence.** ORT, stage 1, u16, mmap, `VmHWM`: define
at first use. A glossary is not a substitute.

**Numbers carry their worst case.** "1.4 MB for `src`, up to 40 MB for a large
tree" beats "can be large". Every cost claim needs a unit and the shape that
makes it bad; a range with no shape is a guess dressed as a measurement.

**Name the contradiction.** If code and document disagree, show both and offer
the choice. Choosing silently is the failure.

**Do not write like a model.** No negative parallelism ("not X, it's Y"), no
"here's the kicker", no rhetorical question answered on the next line, no
three-item lists padded to four, no bold-first bullets, no em dashes for drama,
no adverbs doing the work of facts ("quietly", "fundamentally", "remarkably").
The long form is the deslopify guide:
`~/.config/opencode/skills/deslopify/references/style_guide.md`.

**Length.** Say it once. If a paragraph repeats the previous one, delete it.

## Non-negotiable constraints

Violating these is a design regression, not a trade-off. Each has a reason in
`SPEC.md §2` — challenge the reason with evidence, never with preference.

1. **One daemon per `(model_id, runtime)`.** `egr serve` holds the embedding
   session and **schedules**: it decides order, concurrency and batching —
   nothing above it does. Clients (`search`, `index`, `quick`) connect; with no
   daemon listening they spawn one and fall back to in-process if that fails. The
   daemon may never make the tool less reliable than in-process.
   The unix-socket `bind()` is the mutex — a second `serve` on the same path
   exits `EADDRINUSE`, no lock file, no PID check. A second daemon is legal only
   with a distinct key or an explicit `--socket`, i.e. never by accident.
   Two edges, both paid for:
   - **`EADDRINUSE` alone is not the whole mutex.** `ECONNREFUSED` is also the
     answer inside a starter's `bind()→listen()` window, so a refused node
     younger than 2 s is presumed STARTING and never unlinked
     (`crates/egr-core/src/daemon/stale.rs` is the single verdict shared by
     `bind()` and `stop()`). A daemon that loses its node to an unlink anyway
     logs loudly and self-exits rather than squatting.
   - **One socket serves every model and runtime; the guard is the residency
     key, not the path.** Before 2026-11-20 each model got its own socket name
     (`infer::socket_key`) so a burn client could not write into an ort index.
     That function is **deleted**: the daemon is multi-model and the socket is
     one fixed name per process (`crates/egr-core/src/daemon/socket.rs`). What
     keeps runtimes apart is the resident key `(model_id, runtime)` plus the
     request's `model_id`, so a mismatched attach is refused by name and never
     silently served (`daemon/residents.rs:197`). Do not reintroduce a per-model
     path; the old defect was five call sites disagreeing about the name.
   Scheduling defaults, measured on 6 cores: **one session, one serial queue, all
   cores per call**. Concurrency is *anti*-optimization here — two simultaneous
   queries measured **0.76×** throughput and +131 MB RSS; batching separate
   requests measured **0.58×** from padding waste. Do not add a thread pool or a
   batcher without new measurements.
   Why the daemon exists: a cold invocation pays **578 ms** of model load
   (session 329 + tokenizer 248) — 98.8% of a small-corpus search — against
   **6.2 ms** warm. And RSS becomes constant rather than multiplicative: ten
   parallel in-process searches are ten × ~250 MB, one daemon is ~290 MB however
   many callers arrive. Bounded RAM is the point, not lower peak.
2. **Nothing big is resident. An index is fine; holding it in RAM is not.**
   Vectors are mmap'd (`vectors.bin`), and any derived structure over roughly
   **50 MB** goes to the DB or mmap as well, never a resident `Vec`. Below that,
   RAM is fine. This is a residency rule, not a ban on indexes.
3. **Exact brute-force scan, no ANN.** This bans ANN *structures* (HNSW, IVF,
   PQ) below ~10M vectors, not indexes as such: an on-disk index or cache is
   allowed, and `quick` may keep one per tree, subject to (2).
   **What limits a `quick` cache is BUILD TIME, not the artifact.**
   (Ray, 2026-11-25.) `quick` is time-budgeted (it refuses over ~10 s
   projected), so a cache is only legitimate if building it fits that budget.
   Measured: a static model costs 0.16 ms/chunk (table gather), so 900 chunks
   is ~144 ms and is affordable; a transformer costs ~0.30 s/chunk, so the same
   900 chunks is ~4.5 min and is not. That is why `search`'s index is a separate
   command and never something `quick` builds inline: a 4 MB tree is ~8 min.
   Residency is unchanged by this: under ~50 MB may sit in RAM, above it goes to
   SQLite or mmap.
4. **The line-window chunker is the baseline, and it stays.** Chunks are cut at
   line boundaries under a char cap so that minified bundles, generated code,
   logs, CSVs and prose all work — a 500k-char single-line file is a named
   regression test. **Tree-sitter is allowed** as an optional per-language
   refinement for files whose language parses, and must fall back to the
   line-window path whenever parsing fails or the grammar is absent. It must
   never become the only path: a parser needs valid syntax, and much of the text
   this tool is for has none.
5. **Model swap is a hard gate**, keyed on the hashed `model_id` (weights +
   tokenizer). Never mix vectors from two models. The runtime is not in that
   identity: `--infer-runtime burn` on an existing index must not trip the gate.
6. **No silent failures.** No `.ok()`, no `let _ =` on a `Result`, no silenced
   `.flatten()`. Propagate, or count-and-name in telemetry.
7. **A read never creates state.** `search`/`status`/`drop` must not create
   `<root>/egr/`; fail in ~2 ms instead. This forbids *implicit* creation on a
   read path. A command that builds an index or cache is a write and must say
   so, in the name (`index`) or in its output.
8. **Destructive intent must be unambiguous.** `drop` with neither a path nor
   `--all`, or with both, is an error. Never guess.
9. **Empty/whitespace query is an error.** Returning arbitrary hits with a
   confident score is the worst failure shape.
10. **Every failure in `--json` mode is one JSON object on stdout** with
    `message` and an actionable `hint`. Exit 1 = command failure, 2 = usage.

## Build architecture

**Nothing recompiles that did not change.** If an edit forces an unrelated
rebuild, that is an architecture bug, not a slow machine. The design and the
reasoning are in `docs/ARCH-BUILD.md`; the short version:

- one binary per heavy dependency family (`egr` links ort, `egr-gpu` links
  burn/cubecl), so editing one never rebuilds the other
- no Cargo features that select a backend in the shipped path; the backend is a
  binary choice (`-p`), because a feature flag rewrites dependency flags and
  costs a 20-30 minute dependency rebuild every time it flips
- Python owns everything that does not call a model, so most edits compile nothing
- a shared `CARGO_TARGET_DIR` for every checkout, so a worktree lane does not
  compile its own dependency tree (`.cargo/config.toml` sets it; `CARGO_TARGET_DIR`
  still overrides)
- `lld` for linking
- `sccache` is **OFF by default** and stays off unless someone asks for a cold
  cache-filling build: it wedged three times in one night (a rustc sat 6h40m on a
  futex, then two builds died inside the wrapper without compiling), and it cannot
  cache crates built with `incremental = true`, which is exactly the dev profile

Do not add a patch for a build-time problem. Change the boundary.

**At v1.0.0-rc1 the duplicated Rust comes out.** Python owns the front end; Rust still
implements the same product so it can be the parity oracle, and that duplication is
bought and paid for until the cut. The plan, the line inventory (~17,400 of 37,268) and
the precondition are in `docs/REMOVAL-rust.md`. The precondition is not a formality:
`search`/`index` have no Python embedder until `egr-gpu --oneshot` serves `Embed`, so
deleting Rust first removes the only model those verbs have. Do not start the deletion
from a lane's own initiative; it is a release decision with a gate that must pass.

### The build loop, measured 2026-11-26 — read this before you build anything

| you want | command | cost |
|---|---|---|
| to know it type-checks | `cargo check -p <crate>` | **0.2-2.5 s** |
| a runnable binary to test against | `cargo build --profile iterate` | seconds once populated |
| the artifact you ship or benchmark | `cargo build --release` | **~10 min** |

The last row is not a slow machine, it is `lto = "thin"`: measured `real 9m55`,
`user 9m34`, for a change to **one file**, because thin LTO re-optimises the whole
dependency graph — 179 MB of binary with burn, cubecl, wgpu and ORT inside it. Do
not measure anything in `release` that `iterate` can answer, and do not run a
release build to smoke-test a code change. That mistake cost two hours today.

`[profile.iterate]` inherits release but sets `lto = "off"`, `incremental = true`,
`opt-level = 1` for our crates and `opt-level = 3` for dependencies. Use it for
development; ship from `release`.

**A profile or feature change recompiles everything.** Two of today's four killed
builds were this in disguise: `--config 'profile.release.lto=false'`, a changed
`rustflags`, or a linker swap rewrites compiler flags for every crate, so cargo
invalidates the whole graph and a "quick check" becomes a 20-30 minute rebuild. If a
build starts compiling `syn` or `turso`, you changed configuration, not code.

**A shared target dir is safe for dependencies, not for workspace members at
different commits.** Measured 2026-11-26 across four worktrees: `cargo check` in one
lane failed with "variant `Response::Stats` has no field named `vram_mb`" against an
`egr-proto` rmeta built by another lane's commit, and a test binary built here carried
`EGR_REPO_ROOT` from a third worktree's build-script output (`strings` showed four
occurrences of a sibling path). Cargo reuses build-script output and member artifacts
by mtime across checkouts, so whichever lane compiled last owns the artifact and a
stale one is accepted as fresh.

Consequence: **anything you intend to quote — a measurement, a gate, a green suite —
must come from a target dir only your tree has used since its last edit.** Cheapest
correct move in a lane: `cargo clean -p egr-core -p egr-proto` (dependencies survive,
members rebuild in seconds) or export a private `CARGO_TARGET_DIR`. Exploratory
`cargo check` can share; a number cannot.

**The baked `EGR_REPO_ROOT` no longer decides where MODEL artifacts come from.**
`models_root()` resolves `EGR_MODELS_DIR` → `<checkout>/models` →
`$XDG_DATA_HOME/egr/models` → a refusal listing all three
(`crates/egr-core/src/models/root.rs`), so a binary run out of `target/` finds the
user's weights instead of whichever worktree compiled last; a lane that wants
determinism sets `EGR_MODELS_DIR` rather than trusting the bake. The paragraph
above still holds for `probe/` and `bench/` fixtures, which stay checkout-relative.

**Never put a linker in `rustflags`.** `-C link-arg=-fuse-ld=mold` is a rustc flag
and invalidates every fingerprint; `target.<triple>.linker = "mold"` changes only the
link step.

**`cargo:rustc-env` is exported to the TEST PROCESS ENVIRONMENT, not just the
compiler.** Verified 2026-11-26 with a two-file crate: a build script emitting
`cargo:rustc-env=X=y` makes `std::env::var("X")` return `y` and `X=y` appear in
`/proc/self/environ` of the test binary, which never saw it from the shell. So
`egr-core`'s baked `EGR_REPO_ROOT` silently overrode a lane's
`EGR_REPO_ROOT=<checkout>`, and a `cargo test` run could load `models/` from
another checkout — the baked value came from whichever worktree last compiled in
the shared target dir (`repo_root() = /tmp/opencode/egr-base` was measured). A
direct run of the same test binary honours the shell value, so the two disagree.
The bake is now a compile-time `env!("CARGO_MANIFEST_DIR")` in `lib.rs` with no
build script, and the pin works again; check what a run actually reads with
`cargo test -p egr-core --lib -- repo_root_tests -- --nocapture` (prints
`repo_root() = …`).

## Stage: alpha, and what that means for decisions

(Ray, 2026-11-25.) egr is alpha. Polishing is always later work. When a choice
trades tidiness for development speed, take speed.

- **Dependencies are cheap.** Add a crate or a Python package when it removes work.
  The old "justify every dependency" rule still applies to the SHIPPED path, and
  only so a reader can see why; it is not a gate on development.
- **Process count is not a constraint.** One binary, one process, two processes,
  five: whatever makes the next change faster. The single-binary requirement is
  gone; so is any "two processes only" intuition.
- **Split before you optimise.** If one crate or binary is slow to build, split its
  parts and accept the extra process. A 30-minute dependency rebuild is worse than
  any packaging cost.
- **Correctness gates stay.** Alpha is not permission to skip the byte-identical
  checks on the chunker, the ceremony or the ranking: those exist because a silent
  drift invalidates every measured number, and a wrong measurement is worse than
  a slow build.

## Python practices

Target: **Python 3.12**, and it is the bare minimum, not a target to grow into.
`ty` (type checker) and `pydantic` 2 are installed; `pytest` is the test runner.

- **Modern syntax, always.** `X | None`, not `Optional[X]`; `list[str]`, not
  `List[str]`; `type Vec = list[float]` (PEP 695); `match` for multi-branch
  dispatch; `f"{x=}"` when it helps; dataclasses with `slots=True, frozen=True`
  for value types. No `from __future__ import annotations` needed at 3.12.
- **Annotate every public function and every returned shape.** `ty` runs in the
  editor, so an unannotated boundary is a hole in the feedback loop.
- **pydantic at process boundaries only**: CLI arguments, JSON envelopes, wire
  messages. Not for internal data — a `dataclass` is cheaper and clearer.
  **Set `model_config = ConfigDict(strict=True, extra="forbid")`.** Measured
  2026-11-25 (ty 0.0.110, pydantic 2.14): ty DOES apply pydantic v2's
  dataclass-transform — it reports `missing-argument` and pydantic-aware
  `LaxInt`/`LaxStr` expected types — but in the default LAX mode `LaxInt` accepts
  any `str`, so `line="not an int"` passes the editor and only fails at runtime.
  Under `strict=True` the same file errors correctly. Constraints like
  `Field(gt=0)` are runtime validation and no checker sees them, by design.
- **Errors are typed and loud.** A specific exception class per failure family,
  never a bare `except:`; the CLI's contract (one JSON object, `message` + `hint`,
  exit 1/2) lives in one place and every command goes through it.
- **Do not hand-roll what a library already does well.** `sqlite3`, `hashlib`,
  `pathlib`, `argparse`, `json` in the stdlib; then a package, if it deletes
  real code. A hand-written protobuf walk, gitignore matcher, retry loop, CSV
  dialect or JSON encoder is a bug farm we would maintain forever.
- **Anything already on the box is free.** The stdlib, distro packages
  (`python3-numpy`, `python3-pydantic`), and system libraries (`libsqlite3`,
  `zlib`, `openssl`, `libcurl`, `libxml2`) cost nothing to adopt: they are
  installed, patched and shipped by the OS. Use them without ceremony.
- **The size test is for wheels WE add.** Two checks, both cheap: (1) installed
  size plus its transitive tree, measured with `pip download --no-deps <pkg>`;
  (2) what it removes. Exotic or heavy packages are the only thing this rule
  guards against. Rule of thumb: under ~5 MB with no heavy transitive tree
  is free; 5-50 MB needs the payoff named in the commit; over ~50 MB needs a
  measurement showing it is the only way (pandas, scipy, torch-class packages
  are usually the wrong tool for a 3 ms code path).
- **Good examples already in play:** `blake3` (~1 MB, replaces a hand-rolled
  hash and matches Rust's), `numpy` (vectors), `pydantic` (boundaries),
  `pathspec` (gitignore semantics, if the walk lane adopts it). **Bad:** pulling
  `pandas` to group rows, `scipy` for one distance function, or a 20 MB package
  for one regex.
- **Modules stay small and acyclic.** Same seam discipline as the old Rust: one
  concern per module, imports point one way (cli -> core -> store).
- **The type loop follows the SESSION ROOT, and a lane must be moved into its
  worktree.** Measured 2026-11-25, both directions: five deliberate errors written
  from a session rooted at the main checkout came back in full; the identical file
  written by a lane whose session was still rooted at the main checkout (while its
  `pwd` was a `/media/ray/data/scratch/*` worktree) produced **nothing**, and
  `aft_inspect` there resolved the path against the main checkout and said "does
  not exist". After `session.move` to the worktree, the same lane got all five
  diagnostics through the write tool, matching `ty check` one for one.
  **So the lane procedure is: create the worktree, spawn the lane, `session.move`
  it into the worktree, then hand over the task.** Verify with `pwd` plus one
  probe write; the `aft_inspect` header does NOT echo the root path, so it cannot
  be used to confirm the binding.
- **Lane procedure lives in `docs/LANE-TEMPLATE.md`.** Worktree, spawn with a
  throwaway turn, `session.move` into the worktree, verify with `pwd` plus one
  probe write, then hand over the brief. Every lane today that skipped the move
  worked blind.
- **A lane still runs `ty check` before reporting.** The loop's absence is silent,
  so the belt stays on: a clean edit emits no status bar at all in a subagent, and
  an out-of-root write says only "Created new file.".
- **Tests are parity tests.** Ported layers are gated on byte-identical output
  against the Rust binary while it exists: `tests/test_*_parity.py`, with a
  committed golden fixture so the suite runs without the binary, plus a live run
  when `$EGR_BIN` is set.
- **A Python harness is the most likely thing to OOM this box.** Both OOMs in this
  project were Python, and neither was the interpreter: a probe killed twice at 3.9 and
  4.08 GB anon, and another where a 60k-char minified chunk made a 28-row padded batch
  request a 28.6 GB attention arena. Rules for any harness a lane writes: per-file loops
  rather than a whole corpus in a list; bucket by length instead of padding to the longest
  row; cap `rows x max_len^2` BEFORE the forward (ORT sizes its arena from the padded
  shape); free batches between pages; `free -m` before a loop over thousands of documents.
  Reference: `pyegr quick` peaks at 275 MB for a 1.4 MB tree and that is the walked text.
  A harness over ~1.5 GB is doing one of those four things.

- **No `print` in library code.** Output goes through the one renderer; debug
  goes to stderr and is silenced by `--quiet`.
- **Extension strategy: pure Python, then C, then nothing.** CPython's native
  interface IS the C API — every Python object is a `PyObject*` — so a C
  extension is the shortest path between the two languages, and a C file compiles
  in about a second against Rust's minutes. Use it only for a profiled hot kernel
  that numpy cannot express. `ctypes`/`cffi` over a plain shared library is even
  cheaper when the call is coarse-grained.
- **None of the three has an "interface tax".** C, Cython and PyO3 all end up
  calling the same `PyObject` C API, so the runtime cost of a call is the same
  class for all three (tens of nanoseconds). What differs is the build step, the
  syntax, and how many values cross the boundary per call — converting a Python
  list to a C array is O(n) whatever wrote the extension, which is exactly why a
  single numpy call over a contiguous buffer beats any loop.
- **No Cython.** It adds a non-Python dialect plus a build step for loops that
  `numpy` usually already vectorises; the measured scan (20k rows, 256 dims) is
  3.7 ms in numpy against 470 ms pure Python, so the case for a transpiled loop
  has not appeared.
- **Rust stays only where its crates are.** burn, cubecl and ort have no
  equivalent in C, so the inference daemons are Rust and nothing else is. PyO3 is
  a thin wrapper over the same C API, not a slower bridge; the argument against
  it here is build time, not call overhead.
- **Do not re-implement the chunker or the ceremony twice.** One implementation
  each, or the numbers stop meaning anything.

## Daemons belong to the lane that started them

(Ray, 2026-11-26.) A lane must never use the default socket. Measured: a daemon on
`/run/user/1000/egr/daemon.sock` sat at **119% CPU and 939 MB RSS for 31 minutes**
while lanes ran, and the box OOM'd with it resident. It was started by something
that did not clean up.

Rules:

- Start daemons with an explicit `--socket /tmp/opencode/<lane>/d.sock`.
- Stop the daemon you started before you report; `--idle 120` is the backstop, not
  the plan.
- After any lane, check `pgrep -af "egr serve"` and kill what you own. A daemon
  with `--no-warm` and an explicit socket is cheap; a default-socket one is shared
  state and other work inherits its cost.
- `status --fleet` does not sweep explicit sockets, so a private daemon is invisible
  to it — say its path in the report.

## MCP servers leak one process per use, and it is the harness, not us

(2026-11-26, twice in one night.) `opencode serve` spawns a fresh MCP server per
session/tool use and never reaps the old ones. Measured: **15 `egr-mcp` processes at
85 MB each (1.27 GB)**, and separately six `free-search-mcp` python processes at
126-127 MB each — all children of the same `opencode serve` pid, none exiting.

That aggregate was the deficit behind the OOM that the kernel blamed on rustc.

What we control, and what we do not:

- The wrapper cannot fix it: the parent owns the lifecycle. An idle-exit would only
  trade a leak for a dead server mid-session.
- The sweep does work: `pkill -9 -f "egr-mcp/.venv/bin"` and
  `pkill -9 -f "free-search-mcp/bin/python"` returned ~550 MB in one go.
- `pgrep -cf egr-mcp` counts your own shell's command line. Count with
  `ps -eo args | grep "/egr-mcp/.venv/bin" | grep -v grep | wc -l`.
- Report it upstream. Until then, sweep before starting anything heavy.

## Lane concurrency, and the OOM it caused

(Ray, 2026-11-26.) **Two lanes at a time, never four.** Four concurrent lanes —
three Python plus a Rust workspace check — took this 7.6 GB box to 1.7 GB
available and OOM'd the editor session. The arithmetic is the same one that
already governs builds: desktop floor ~2.2 GB, `opencode serve` ~1.3 GB, each
Python lane 100-300 MB, and a `cargo check --workspace --all-targets` far more
than the single-package check it replaces.

Two rules follow:

- **Scope a check to what changed.** `cargo check -p <crate>` while other work
  runs; `--workspace --all-targets` only when the box is otherwise idle.
- **Check `free -m` and `pgrep -cf rustc` before starting a lane**, not once at
  the top of the session. The same rule that applies to a build applies to four
  of them.

## Hard rules for this repo

- **The tool is `shell`, and there is no `bash` tool.** Run every command
  through `shell` — `cargo build`, `git status`, `grep`, a pipeline, anything.
  There is no `bash` tool to call, so a lane that "uses the bash tool" is
  writing a call that does not exist and wasting a turn discovering it. If you
  catch yourself about to name a `bash` tool, that is the mistake: use `shell`.
- **Hard cap 35 KB (35,840 B) per source file; aim ~30 KB.** This applies to
  PYTHON too, and for a different reason than in Rust: not compile time, but the
  fact that a reviewer reads the whole file. `egr_mcp/egr_mcp/client.py` is the
  live example — a backend selector pushed it to 38,253 B, so something had to
  leave; the honest answer is the smallest thing that unblocks it, not the largest
  thing that could be rationalised.
  Split at a natural
  seam, one file per commit, public API unchanged (`pub use` re-exports). A test
  edit during a pure split means the seam is wrong. **No file is currently over
  cap**, measured 2026-11-26: the nearest are
  `crates/egr-core/src/daemon/worker.rs` 35,751 B,
  `crates/egr-proto/src/lib.rs` 35,606 B and
  `crates/egr-core/src/quick/mod.rs` 35,072 B. Watch-list:
  `crates/egr-core/src/quick/tests.rs` 33,559 B — put new quick tests in a NEW
  file under `crates/egr-core/src/quick/`; `crates/egr-gpu/src/gemma2_rt.rs`
  32,967 B.
- **Zero build warnings.** A new warning is a bug.
- **No new dependencies without justification** in the commit message. Direct
  deps today: clap, rusqlite (bundled SQLite + FTS5), memmap2, serde, blake3,
  sha2, anyhow, ort, ndarray, tokenizers, ignore, toml, plus — in `egr-gpu` only —
  burn, burn-wgpu, cubecl, cubecl-environment, cubecl-wgpu (all four GPU-line
  crates are already in the tree at pinned versions; `cubecl-wgpu` is named
  only so `infer::gpu` can reach the wgpu cubecl links — no new compile unit,
  no second copy). `serde_json` arrives **transitively** through burn and is not used
  by egr's own code — the wire format and `crates/egr-gpu/src/safetensors.rs` are
  hand-rolled on std. Keeping that literal is a choice, not an accident.
- **No agent builds a search index.** `egr index` pins every core for minutes
  (measured ~8 min per 4 MB) and reads as a hung process. It is an operator
  action from the CLI. Agents use `quick` (no index, no state) or `search`
  against an index that already exists; check `egr status --root <path> --json`
  first. This applies to every subagent, every harness and every script a lane
  writes. The MCP surface does not expose `index` for the same reason.
- **Tests must pass.** `cargo test --release`. Do not trust a number in this
  file — run it.
- **Arm every command with a timeout.** A hung process looks identical to a
  working one. Full suite: `timeout 900 env -u ORT_DYLIB_PATH cargo test
  --release`. Anything touching a socket, daemon or pipe gets an explicit bound.
  Kill and diagnose a run whose log stops advancing; never wait on it.
- **Comment the *why*, cite the spec section, record measurements.** A comment
  that restates the code is noise; one recording "measured 4.2×, here is how"
  prevents a regression.
- **Comments are TERSE and DENSE: telegraphic lines, numbers over adjectives.**
  (Ray, 2026-11-25.) A comment earns its lines by carrying facts the code cannot
  — a measurement, a trap, a rejected alternative — and pays for them in as few
  words as possible. No narrating what the next line does, no "this is
  important", no story arc. Cut every sentence that survives deleting its
  adjectives.
  ```rust
  // BAD — 40 words, one fact, restates the code
  // We need to be careful here because the environment may have been set up
  // already by the time the device gets created, which would mean that our
  // configuration is silently ignored and the cache ends up somewhere else.
  if !Config::try_set(cfg) { ... }

  // GOOD — 18 words, three facts: the order, the trap, the measurement
  // Must precede device creation: on_loaded() re-applies its own defaults and
  // silently ignores set_root. Measured: cache landed in target/, 2.86 s cold.
  if !Config::try_set(cfg) { ... }
  ```
  Long reasoning belongs in `AGENTS.md`, `SPEC.md` or a `bench/` report, which
  are read once and searched; a code comment is read on every scroll. If a
  comment needs a paragraph, the paragraph is a doc and the comment is a pointer.
  Corollary: a terse comment that omits the *number* is worse than a wordy one
  that includes it — density, not brevity, is the goal.

## Rust practices

- Idiomatic and concise: `Result` + `?` over `unwrap` in non-test code,
  clippy-clean shapes, no `pub` wider than the module needs, `#[derive]` over
  hand-rolled impls where it reads the same. Prefer std over a new dependency —
  but when a macro makes the code clearly better, use the macro. There is no rule
  against macros; the only standing prohibition is silent failure.
- **Development language is not locked to Rust, and that now includes the
  shipped path.** The single-binary contract is gone (Ray, 2026-11-25): a Python
  front end calling a Rust extension (PyO3) and a Rust daemon is a legitimate
  shape, and it is preferred where it cuts build time, which is the bottleneck
  that actually hurts. What still holds: inference stays in Rust because burn,
  cubecl and ort are there, and a second implementation of the chunker or the
  ceremony is forbidden because drift in those silently moves measured numbers.
  Prototypes may use whatever is fastest.
- **Debug logs are written WITH the code, not after.** Every non-obvious branch
  (fallback, retry, race guard, clamp) ships its `eprintln!` in the same edit,
  naming what happened and the values that decided it. stderr only, never stdout
  (stdout is the JSON contract), suppressed by `--quiet`. Noise test: a log
  firing on every hit is telemetry and belongs in the JSON; a log on the weird
  path belongs in the code. Never "add logging later" — a lane that ships a
  silent branch and promises logs afterwards is shipping an unobservable branch.

## Build & test

All of these run through the `shell` tool (there is no `bash` tool).

```bash
cd /media/ray/data/maintainance/basic-RE/egr
env -u ORT_DYLIB_PATH cargo build --release --workspace   # both binaries
env -u ORT_DYLIB_PATH cargo test --profile iterate --workspace
```

`ORT_DYLIB_PATH` points at a stale 1.24 dylib on this machine; the crate
statically links ORT 1.31 and misbehaves against the dynamic one. Always unset it.

**The daemon is a separate binary, and tests that reach a model need it built in
the SAME profile.** Since 2026-11-26 `egr` does not link burn: `serve` and
`--check-burn` exec `egr-gpu` (argv forwarded, same process replaced), and
`quick`'s judge SPAWNS `egr-gpu serve` when no daemon answers
(falling back to `egr-gpu --oneshot` only when that spawn cannot happen). A test
that drives `quick::run` therefore needs `target/<profile>/egr-gpu` beside the
test binary (the resolver looks in `deps/../`), so run
`env -u ORT_DYLIB_PATH cargo build -p egr-gpu --release` before
`cargo test --release`, or set `EGR_GPU_BIN` to one. A missing binary is a named
refusal, not a silent in-process load — with no binary there is no scorer.

**Do not run `probe/run.sh`** unless asked: it indexes the probe corpus once per
backend and pins all six cores for minutes. It is the model gate, not a unit test.

## Layout

**`./egr` is the Python front end (2026-11-27).** It execs `python3 -P -m pyegr`
with the checkout on `PYTHONPATH`; `./oracle-egr` is the Rust binary, kept only
as the byte-parity oracle and deleted at rc1 (`docs/REMOVAL-rust.md`); `./egr-py`
is an alias kept one release. `egr-gpu` is the only Rust artifact in the product:
`serve`/`--check-burn` exec it, and `search`/`index`/`quick` start it
(`egr-gpu serve --detach --no-warm --idle 300 --socket <EGR_SOCKET>`) when no
daemon answers, then poll `ping` for up to 10 s. Measured 2026-11-27 on
`probe/corpus`, k=3: cold `quick` 11.3 s (spawn + the judge's first load), next
call 0.45 s, one daemon, identical hits. A lane's `EGR_SOCKET` pin therefore
decides where a spawned daemon lands — never let it be the default.

Five crates plus the thin root package `egr` (split landed 2026-11-26):

```
egr                    launcher -> python3 -P -m pyegr (the product)
oracle-egr             launcher -> the Rust binary (parity only)
src/main.rs            root package `egr`: dispatch (argv -> command), 19,281 B
src/cli.rs             ... and its clap surface: Cli + Cmd enum, 9,605 B
crates/egr-proto/      wire types + frame codec (`lib.rs`, `rows.rs`); anyhow only
crates/egr-core/       chunker, ceremony, store (`store/`), search, quick
                       (`quick/`), commands (`commands/`), daemon supervisor and
                       client (`daemon/`, `remote/`), model registry, ort runtime
                       (`infer/ort_rt.rs`), embedders, judge, limits, freshness
crates/egr-gpu/        LIB + BIN. burn/cubecl: burn_rt, gemma2_rt, gemma2_rope,
                       modernbert_scorer, safetensors, `--check-burn`; the bin
                       is `egr-gpu` (`serve`, `--oneshot`, `--check-burn`)
pyegr/                 the front end itself, ported layer by layer
                       (docs/MIGRATION-PYTHON.md)
egr-mcp/               FastMCP stdio wrapper shelling out to `egr --json`
probe/ models/ bench/  model gate, gitignored weights, banked measurements
tests/                 the front end's integration tests
```

## The data model in one paragraph

SQLite (`<root>/egr/index.db`) holds chunk text, metadata, per-chunk
`mtime`/`size`/`hash` and an FTS5 index. Vectors live in
`<root>/egr/vectors.bin` — an EGR2 header, per-dim int8 calibration scales, an
explicit rowid map, then int8 rows. The rowid map is inside the file on purpose:
DB and vectors are one artifact and cannot drift. `chunk_vectors(key, model_id,
dim, vec)` caches embeddings by the blake3 of the **exact string handed to the
embedder** (ceremony applied), so only changed chunks are re-embedded — and a
model or ceremony change invalidates everything, by design.

`meta.runtime` records which runtime wrote the vectors. Burn f32 and ort int8
measure **~0.95 cosine apart** and `model_id` excludes the runtime, so the marker
is the only thing stopping one `vectors.bin` from holding two populations: an
explicit `--infer-runtime`/`EGR_INFER_RUNTIME` that contradicts it is REFUSED
(exit 1, one JSON object naming both and both fixes) by `pyegr/runtime_gate.py`,
the single implementation both `index` and `search` call. A pre-marker index is
treated as `ort` and `status` reports it with `runtime_recorded: false`; a
non-`ort`/`burn` value is a corrupt index, not a default. A rebuild cannot change
the runtime without `--force`, whose park also drops the runtime-blind embedding
cache. `--embedder stub` writes no marker (no runtime produced those rows).

Note: `resolve()` selects `id, path, start_line, end_line, mtime, size`
(src/store/chunks.rs:320). `src/freshness.rs` compares that stored `mtime`
against the live file and stamps every hit with `stale`
(fresh/changed/deleted/unknown) + `indexed_mtime`, so a citation is checkable
without re-indexing.

## Probe and benchmark harness discipline

Every rule below was paid for by a real failure.

- **Dry-run on ONE input and look at the output** before launching over the full
  set. Three hundred runs once read the wrong TSV column. "It terminated" is not
  "it worked".
- **Never discard stderr.** `2>/dev/null` is how a Rust exit-101 panic reads as
  silent success. Log stderr, check per-run exit codes, and do not `set -e` in a
  driver — one failed query is a recorded failure, not a killed sweep.
- **Heredocs eat stdin.** `python3 - <<EOF` inside a pipeline starves the pipe.
  Put parsers in real files.
- **Verify input schemas.** `probe/queries.tsv` is
  `stratum, category, query, expected_path`. Print the first parsed row before
  the first real run.
- **Test a model from ITS OWN best environment first, then narrow.** Read the
  author's runtime, export variant, native context and ceremony, and run the
  first gate with those; narrow toward egr's environment one knob at a time,
  recording what each step costs. Never inherit another model's knobs — the bekko
  gate truncated an 8192-ctx model to f2llm's 2048 for no sanctioned reason.
  Ship a "best-env" column beside the "egr-env" column so a loss is attributable
  to the model, not the harness.
- **Replica numbers must be labelled replica numbers.** A harness that cannot
  drive the real binary must say so, and must reproduce the known baseline
  before measuring a change to it.

## Process-rule propagation and staging

`ctx_memory` pins do **not** travel to cold-start subagents — AGENTS.md is the
only file every lane reads, so critical process rules belong here.

**Stage immediately.** Benchmark and probe artifacts are copied into `bench/` in
the repo as soon as the run that produced them finishes. `/tmp` is wiped on
reboot and has already destroyed hours of measurements. `/tmp/opencode/` is for
disposable intermediates only; anything whose numbers get cited lives in `bench/`.

## The box, and OOM discipline

**Specs.** i5-12400F, 6 physical cores / 12 threads, ~7.6 GB RAM shared with an
active desktop, AMD RX 580 8 GB (Vulkan works via RADV; no ROCm).
**No AVX-512; AVX2 + AVX-VNNI.** rustc 1.100.0. Disk: `/` ~9 GB free,
`/media/ray/data` ~46 GB free.

**The intent.** This is not a build server — it is somebody's live desktop, and
when it runs out of memory the kernel kills whatever looks cheapest, which has
meant the editor, the browser, and this session mid-sentence. Every OOM here came
from the same act: running several heavy things at once **without adding up what
they cost**. Not once was it one process that was simply too big.

**Before every build and every model load:**

```bash
free -m | awk '/^Mem:/{print "avail", $7, "MB"}'
ps aux --sort=-rss | head -8
pgrep -c rustc; pgrep -c -f 'egr |check-burn|gemma-bench'
```

Two questions, and a "no" to either means you do not start:

1. **Does the sum fit?** Concurrency is allowed; being wrong about the total is
   not. `rustc > 1` is not a rule — it is a prompt to do the arithmetic. Hard
   stops: predicted peak must fit in `avail` minus ~1,000 MB for the desktop, and
   anything already misbehaving (load climbing, swapping, unbounded growth) gets
   no additions. Load belonging to the user or another lane is non-negotiable.
2. **Is there room for this process's measured peak?**

| Heavy thing | Measured peak |
|---|---|
| one rustc, CubeCL/SPIR-V (`pliron_spirv`) | **1,852 MB** |
| one rustc, `egr` crate | ~1,150 MB |
| gemma-2 load (542 MB bf16 → f32) | ~1,080 MB VmHWM; 414 MB RSS at rest |
| gemma-2 in VRAM | 2,784 MB at 32×160; 5.5 GB at 32×640 |
| the desktop floor | **~2,200 MB** (not freeable, not yours) |

**The four ways this went wrong:** (a) parallel work with no arithmetic — two
rustcs plus a loaded model is ~4.2 GB before the desktop on a 7.8 GB box;
(b) starting too soon after boot or another run — give it 30-60 s, and a load
average above ~2 with nothing of ours running means something is still starting;
(c) a `nohup`'d or orphaned build nobody watched — check `pgrep -f cargo` after
any lane death; (d) a padded batch with one long chunk — see `EGR_ATTENTION_UNITS`.

**Build flags that are not optional:** `CARGO_BUILD_JOBS=1`,
`CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_DEBUG=0`, and a target dir on
`/media/ray/data` scratch.

**VERIFIED on the GPU-default build (2026-11-24 22:37, after Brave was closed):**
`cargo test --release` — **284 passed / 0 failed / 6 ignored** (bin) + 34
integration, zero warnings, sentinel exit 0. It required
`--ceiling-ram 1700` at **4,062 MB** available: the two earlier attempts were
KILLED at the default 2,200 and at 2,000 because the test binary now carries the
SPIR-V stack (child peak ~2.56 GB). Smoke on the merged build: default judge
warm **372 ms** (ort 1,253 → 3.4x) with `judge: hs-rerank-1`; `VK_ICD_FILENAMES=
/dev/null` → **exit 0 on ort**; explicit `EGR_INFER_RUNTIME=burn
EGR_BURN_DEVICE=vulkan` with no ICD → **exit 1 and one JSON object** naming the
missing adapter (it was exit 101 with empty stdout before this work).

**The GPU judge is the DEFAULT FEATURE SET since 2026-11-24**
(`default = ["burn-vulkan-full"]`), so a plain `cargo build --release` compiles
the SPIR-V stack: one rustc at **1,852 MB** peak (`pliron_spirv`), ~5 min cold,
a 178 MB binary instead of 41 MB. That is a deliberate cost — `quick`'s judge
is 4-5x faster warm on the card and the daemon holds ~290 MB less system RSS —
and the memory arithmetic above now applies to EVERY build, not just the GPU
lane's. `--no-default-features` still yields the 41 MB ort-only binary, which
is what the ort-vs-burn gates compare against; do not "simplify" the default
back to `[]` without measuring what the judge costs on each axis again.

**A second OOM at jobs=1 is a wall to report, never a retry.** Exit 137, a killed
child, or a session dying without a result is STOP-AND-REPORT.

**`cargo test --release` runs under `bench/tools/sentinel.py`.** The test binary
peaks ~2.0 GB RSS on its own (measured 2026-11-22 by rusage: `--bin egr`
**2,032 MB** peak, 50 s wall; an earlier 2026-11-21 run read 1,913 MB, so treat
1.9-2.0 GB as the band) before anything else is considered, and the box's desktop floor
is ~2.2 GB. An unwrapped run therefore has no headroom to be wrong in, and a
previous suite was OOM-killed at 5.0 GB *total-vm* while reporting 976 MB RSS —
`ps` RSS under-reports a Rust test binary, so "it looked small" is not evidence:

    python3 bench/tools/sentinel.py --ceiling-ram 1200 --ceiling-vram 7000 \
        -- timeout 900 env -u ORT_DYLIB_PATH cargo test --release

`tmp/sentinel.py` does not exist — `bench/tools/sentinel.py` is the only path.
Exit 137 means the sentinel had to kill the child: stop and report, never retry.

The integration tests themselves are cheap (`--embedder stub` everywhere; a stub
daemon measures ~10 MB RSS), so the hazard is the test binary, not a fleet of
model-loading daemons. Do not "fix" it by adding a lock — measure first.

**During the run:** re-check `free -m` between sequential heavy steps, not once at
the start — a reading from two minutes ago says nothing about a compile that is
mid-flight. **Kill and diagnose anything whose log stops advancing for 2
minutes**; a wedged process looks identical to a working one from inside the lane.

- **A build uses the RAM that is free, not a cautious default.** (Ray,
  2026-11-25, twice: "eat the ram during build", "every build must consume
  maximum ram to get the build done faster".) Ask the box instead of guessing:

      python3 bench/tools/jobs.py            # prints CARGO_BUILD_JOBS=<n>
      python3 bench/tools/jobs.py --command  # prints the whole command, sentinel included

  It reads `MemAvailable`, counts PHYSICAL cores (6 here, not 12 threads), and
  divides by a measured peak. Measured peaks 2026-11-26: our crates ~1.15 GB,
  burn/cubecl 1.2-1.8 GB, `pliron_spirv` **1.85 GB** — so pass `--peak 1850`
  when a cold SPIR-V build is expected. Verified: a two-job release build of
  `egr-gpu` took 5m16 real / 9m55 user and never fell below ~2.1 GB available,
  so **2 was correct at 3.4 GB and 3 would not have fitted**. More RAM, not a
  bigger number, is what buys more jobs on this box.

- **One command shape: `--workspace`, never `-p <member>` for a build.** Cargo
  re-resolves feature unification per selection, so `-p egr-gpu` can rebuild a
  dependency graph the workspace build already had (measured: 87 `Compiling`
  lines on a member build whose deps were current). A full `--workspace` build
  is the cheap one, because it reuses exactly what the last one produced. `-p`
  is for `check` and for tests, not for producing artifacts.
- **No build at all while the architecture work is open.** Until the workspace
  split and the build-optimisation pass land, a lane verifies with
  `cargo check` (a few seconds) and reports anything it could not verify without
  a full build. Release builds are the thing being fixed; paying 302 s to prove a
  registry entry is the behaviour under repair.
- **The sentinel's `--ceiling-ram` is a RESERVE, and it defaults to 2.5 GiB**
  (2026-11-24). It is how much system RAM is kept AVAILABLE for everything else;
  the child may use everything above it, and the start line now prints that
  headroom (`child may use N MB`) so a build's budget is never a guess. The old
  default was 700 MB and callers passed 1200, which killed healthy builds that
  were legitimately using 2.5 GB. Do not pass `--ceiling-ram` at all unless you
  have a reason; the default is now the calibrated one.
  **Start gate = reserve + this build's measured peak**, so a build is allowed
  its 2-2.5 GB: >= 4,400 MB available for a CubeCL/SPIR-V build (1,852 MB
  rustc), >= 3,800 MB for a plain `egr` rebuild (1,150 MB), >= 4,600 MB for the
  full test binary (2.0 GB). Refusing to start with 3.5 GB free is the same
  failure as OOMing, just quieter — but so is starting a 1.85 GB build with only
  1.8 GB of headroom.
  `EGR_SENTINEL_RAM_MB` overrides it; a VRAM counter that cannot be read now
  says so instead of quietly guarding only half the box (the path used to be
  hardcoded to `card1`).
- **Check the process table, not only memory.** The box idles ~2.2 GB from its
  ceiling, so a lane that trusts `free -h` alone can still OOM: the harness lands
  on top of an already-tight floor. `ps aux --sort=-rss` before you add to it.
- **`cargo`/`rustc` may take 25-30% of total (1,950-2,340 MB) when it is the only
  heavy process** — that is within budget and is **not** a reason to abort a
  build. It is not a per-process allowance you may multiply. A rustc that looks
  like it is only using 12% is usually idle-phase compilation; it grows to ~1.1 GB
  when it reaches `egr`.
- **One model session per process.** Never fp32+int8 or two models together.
- Cap `batch × seq²` **before** batching, not after (the ettin probe learned this
  with a 60k-char chunk → 28.6 GB arena request).

**Environment traps.** `env -u ORT_DYLIB_PATH` on every cargo/python command.
`/tmp/opencode/` is the approved scratch space. System `python3` carries
onnxruntime 1.27.0, numpy 2.5.0, tokenizers 0.23.3. There is **no** fastmcp in
the system python and no `egr-mcp/.venv` in the tree — install one if you need to
run the MCP server. No torch; if a job needs it for **export only**, install the
CPU wheel (`--index-url https://download.pytorch.org/whl/cpu`, ~176 MB, never the
CUDA wheel), and torch numbers are never the shipped-path number.

**Keep this section current.** New venv, new trap, new measured constant — add it
here, dated.

## Working agreements

- **Read before writing.** `SPEC.md` §9 lists known gaps; do not "discover" one
  and fix it in a vacuum — it may be deliberate.
- **Measure, then claim.** Every performance or quality statement in a commit
  message needs a number from a real run on this machine, with the command.
- **Report contradictions.** Code and `SPEC.md` disagreeing is a finding — say
  so instead of silently following one.
- **Keep `SPEC.md` and `CLI.md` true.** They are the contract; stale docs are a
  bug of the same severity as stale code.
- **One concern per commit.** A refactor and a behaviour change in one commit
  cannot be audited.
- **Never index the repo's own `reference/` tree** unless you mean to.

## Where things are going

- **GPU judge: the prize is SYSTEM RAM, not just speed (2026-11-23).** Every OOM
  on this box has been system RAM; VRAM has never once been the binding
  constraint (8 GB card, typically 2-3 GB used). Measured on gemma: burn-Vulkan
  holds **415 MB RSS** against burn-flex's **1,222 MB** — the weights and the
  arena move to VRAM and stop competing with the desktop. `hs1` today costs the
  daemon **~500-600 MB of system RAM** at peak (`VmHWM == VmRSS`, because ORT
  never returns its arena). Put the judge on the card and that becomes ~455 MB
  of VRAM (f32, since Polaris has no fp16 compute) plus scratch, with system RSS
  back near the daemon baseline. That is the strongest argument for the GPU
  judge on this machine — anything else it buys is secondary.
  Prerequisites, all verified 2026-11-23:
  - **No `model.safetensors` for hs1 and no recorded upstream repo id.** Our
    artifact is the ONNX pair (`model.onnx` 320,806 B + `model.onnx.data`
    ~160 MB, hash-pinned in `SHA256SUMS`). The staged scratch copy from
    2026-11-17 is **gone**. The ONNX external-data table IS walkable: 53
    `model.onnx.data` references and readable initializer names (`model.classifier.weight`,
    `model.head.norm.weight`, `model.model.embeddings.tok_embeddings.weight`, …)
    — the same hand-rolled protobuf walk as `quick/locator.rs`, not a new dep.
    Extract the tensors to a safetensors, and treat the extraction as verified
    only when a numpy reference built from it reproduces ORT's logits.
  - **`safetensors.rs` cannot read F16.** It measures F16 at 2 bytes but
    `read_f32` only converts `BF16` and `F32`; `F16` falls to the
    `unsupported dtype` arm. Either widen it (a real half decode, not a bit
    shift) or have the extractor write f32. f32 is the simpler and the honest
    size for a card with no fp16 compute: 113.8M params -> ~455 MB.
  - hs1 shape, from `models/hs-rerank-1/config.json`: `ModernBertForSequenceClassification`,
    8 layers, hidden 384, vocab 256,000, 8192 positions, `classifier_dropout: 0.0`,
    `Pooling::GraphScalar`, `ceremony::Kind::Judge`.
  - `burn` on the judge is a **scorer**, so the numerics gate is LOGITS, not
    vectors: rank agreement plus logit cosine against ORT on the banked pair
    fixtures. `numerics::GATE_MIN_COSINE` compares embeddings and does not fit.
- **The GPU judge is the DEFAULT PATH (2026-11-24, Ray-directed: "not an
  option ... especially for `egr quick`").** Two halves, and both are load
  bearing:
  - *The seat*: `RuntimeKind::resolved_judge` — an explicit `EGR_INFER_RUNTIME`
    wins, else burn when the `egr-gpu` binary is present AND `infer::gpu::probe()`
    finds a usable Vulkan adapter, else ort. The embedder seat keeps
    `resolved()` = ort, because an index's vectors are not runtime-keyed and
    that flip needs its own measurement.
  - *The probe*: `crates/egr-gpu/src/gpu.rs` ENUMERATES adapters through the wgpu
    that cubecl links. It exists because cubecl's device init does
    `.expect("Unable to acquire wgpu device")` on a client worker thread — a
    machine with no ICD exits **101** with empty stdout, and `catch_unwind`
    cannot see another thread's panic (T4 §2.1). Without the probe the default
    would panic on every box without a working driver; with it, the fallback is
    one stderr line and ort.
  burn has NO CPU device: `flex` was removed as a selectable backend
  (2026-11-27) and ORT owns the CPU seat, so `--infer-runtime ort` is the only
  CPU story. An index records the runtime that wrote its vectors
  (`meta.runtime`) and a contradicting `--infer-runtime` is refused by name
  (`crates/egr-core/src/commands/runtime.rs`) — the two populations are ~0.95
  cosine apart.
  The one real cost is the SPIR-V compile (`pliron_spirv`, measured **1,852 MB**
  rustc peak) and it is a SEQUENCING problem, not a reason to pick the wrong
  backend: `free -m` ≥ 3,000 MB, `pgrep -c rustc` = 0, no model loaded anywhere,
  jobs=1, debug=0, incremental=0, 1,800 s timeout, sentinel. Exit 137 is
  stop-and-report; report "build blocked, needs N MB" rather than squeezing.
- **One gate per backend claim, and two implementations are enough.** A third
  (a numpy reference) only adds a way to be confused about which side is wrong;
  burn-vs-ORT on the same pairs settles it. For a scorer the numbers are logit
  cosine, exact ranking agreement, and max absolute logit delta — never a
  vector cosine, because `numerics::GATE_MIN_COSINE` compares embeddings.
- **hs1 on GPU is SHIPPED-SHAPE and measured (2026-11-24) — it wins on BOTH axes.**
  `--features burn-vulkan-full` + `EGR_BURN_DEVICE=vulkan` + `--infer-runtime burn`,
  daemon-served. Two shapes, both banked in `bench/hs-rerank-1/gpu-gate/`:

  | shape | arm | judge ms (warm) | total ms |
  |---|---|---|---|
  | shipped 28-pair | ORT | 1,258-1,415 (med 1,299) | — |
  | shipped 28-pair | burn-Vulkan | **316-324 (med 319)** | — |
  | `quick` k=8, probe corpus | ORT | 830-891 | 919-981 |
  | `quick` k=8, probe corpus | burn-Vulkan | **159-179** | **250-276** |

  **~4-5x faster warm**, ranking identical. Numerics: logit cosine 0.9999937,
  ranking 24/24 EXACT, on BOTH flex and Vulkan — the 7.6e-2 logit delta is the
  ONNX's uint8 `tok_embeddings` against the safetensors' F16, so burn is the
  higher-precision side.
  **The RAM win is STEADY-STATE, not peak — state it that way.** Daemon RSS:
  ORT 530 MB steady; burn-Vulkan **240 MB steady** but **`VmHWM` 896 MB** (the
  load transient). So idle holding costs ~290 MB less, while a daemon that has
  just loaded peaks ~366 MB higher before settling. Anyone quoting "less RAM"
  must quote both, or the next OOM investigation will not find it.
  VRAM +1,760 MB: ~455 MB is the f32 weight copy (no mmap across PCIe, no fp16
  compute on Polaris), the rest is cubecl's Adaptive pool holding peak pages.
  **Cold start: partly fixed, still slow (`935491a`, verified 2026-11-24).**
  Two silent defects made the cache useless: `environment::set_root`/`activate`
  were UNDONE when the first `CubeClRuntimeConfig::get()` ran `on_loaded()` and
  re-applied its own defaults (the cache was landing in
  `target/environment/default.db`), and `compilation.cache` defaults to FALSE so
  SPIR-V was never persisted. Both are fixed by seeding `CubeClRuntimeConfig`
  with `try_set` before any device exists. Independently verified: the cache is
  now `~/.cache/egr/cubecl/egr-vulkan.db` (2 MB, 321 entries),
  `target/environment/` is empty, and a cold call logs **0**
  kernel compilations (was 57).
  **But the end state does not reproduce the lane's 1.40 s.** Measured here at
  HEAD, three daemon restarts each: `src` k=3 → **2,742 ms** judge on the first
  call, `probe/corpus` k=8 → **3,617 ms**; warm 253-266 ms. The daemon log
  decomposes it: `loaded scorer hs-rerank-1` **1,126-1,576 ms** (456 MB f32 into
  VRAM) plus **~1.2-1.6 s** on the first forward that is NOT compilation.
  So T1's bar (<1 s) is unmet and the fix is not another cache knob: it is
  **warming the daemon at start** — load the scorer eagerly and run one dummy
  forward, so the user's first query is warm. Never read a cold number as
  throughput.
  **Warming is SHIPPED (2026-11-24, `087a8c8`) and the bar is still unmet — the
  reason is a per-shape cost, not a knob.** `serve`/`--detach` load hs1 and run
  one 40-pair forward before answering `ping`; `--no-warm` opts out and the
  client-driven auto-spawn always passes it (warming takes 2.2 s ort / 2.1-3.2 s
  Vulkan against a 5 s spawn budget). Measured, 3 restarts per arm, `src` k=3:
  first-call judge **3,302 → 2,066 ms (Vulkan)** and **2,533 → 1,567 ms (ort)**,
  steady state unchanged (281-289 / 1,536-1,627 ms). The residual is burn's
  kernel specialisation **per (batch, sequence) shape**: after a warm at one
  shape the next real shape costs 2,037 ms, a different corpus 1,209 ms, and any
  repeat 120-289 ms. A synthetic warm covers one shape; which shapes a query
  hits depends on its candidate lengths. Also: "1.2-1.6 s first forward" is not
  a constant — 1,030-1,070 ms in five runs, 5,024 ms with the GPU contended.
  Full numbers in `docs/REPORT-T1.md`.
  Method: RSS from the LISTENER pid (not the ~24 MB detach shim) and VRAM from
  the daemon's drm fdinfo (not whole-card, which includes the desktop).
- **The front end is small** (2026-11-26): **19,281 B** in `src/main.rs` and
  9,605 B in `src/cli.rs`, because the global flags moved to
  `egr_core::flags` (shared with `egr-gpu`, which `serve` execs with this argv)
  and every command body lives in `crates/egr-core/src/commands/`. A new FLAG is
  a `flags.rs` edit; a new dispatch arm is a `main.rs` edit.
  `crates/egr-core/src/quick/mod.rs` is at 35,072 B (768 B of headroom) —
  anything new in it must go somewhere else or pay for a split.
- **The 56-79 chunk band is UNMEASURED, and it now runs 25/28** (2026-11-23,
  `8030abd`). `plan_with` used to decide `deep` against `UNION_CAP` (threshold
  56) while the deep route selected `UNION_CAP_NL_LARGE` (cap 40), so that band
  got depth 40 into a 40-slot union the static leg could fill alone. It now
  decides against the cap it selects, so the shipped threshold is 80 and the
  band falls back to depth 25 / cap 28. That is the direction the measurements
  support — the probe (50 chunks) measured depth 40 as 44/48 vs 45/48, harmful —
  but **nothing has been measured between 50 and CoREB's ~900**, so the boundary
  itself is reasoned, not tested. `the_deep_threshold_is_twice_the_cap_the_deep_route_selects`
  pins 79 vs 80; a synthetic ~60-chunk tree with known answers at static ranks
  20-40 is what would settle whether 80 is right.
- **`quick`'s refusal time depends on tree shape, not on the gate firing at the
  first entry.** Measured 2026-11-25 through the Python census: a small tree
  refuses in 0.03 s, while `/usr` refuses after **14.69 s** at `~6920 chunks
  (13 MB)` — the budget trips when enough *text* has been walked, not when the
  first file is seen. The old "0.59 s on /usr" figure had no tree shape attached
  and should not be quoted without one.
- **The Rust formatter is OFF until rustfmt can be scoped.** Measured 2026-11-25:
  one `mod` insertion in `src/main.rs` reflowed seven files nobody opened
  (81 insertions, 39 deletions, all cosmetic). Cause, established by the LSP side:
  AFT runs `rustfmt <file>` and rustfmt itself follows `mod child;` into every
  reachable module. The scoped fix (`skip_children`) is nightly-only on a stable
  toolchain, so `formatter.rust = "none"` in `~/.config/cortexkit/aft.jsonc` is the
  working answer. Consequence: a Rust edit is not auto-formatted — run
  `rustfmt src/<file>.rs` yourself, on the one file you changed, never on a module
  root, which recurses.
- **Never make a Rust edit inside `probe/corpus/**`.** Its four `.rs` files are
  deliberately not rustfmt-clean and formatting one moves every banked number.
  They are not reachable through `mod`, so the crate-wide reflow above never
  touched them; the risk is a formatter pointed at that directory.
- **Never `rustfmt` the whole tree.** `rustfmt $(git ls-files '*.rs')` would
  reformat `probe/corpus/**` (17 files) — the measurement fixture — and
  silently move every banked probe number (45/48, the depth-gate table, the
  slice nulls), because chunk boundaries follow bytes. `bench/**` is archived
  measurement output for the same reason. Format `src/` and `tests/` only, and
  after the 2026-11-23 `chore(fmt)` commits they are clean, so an editor's
  auto-format is a no-op instead of a 13-file spread. `tests/serve.rs` is
  45,890 B — already over the 35,840 B cap before that work and left alone.
- **Tests that read or write `EGR_EMBEDDER` / `EGR_NO_DAEMON` / `EGR_SOCKET`
  must hold the env lock.** `src/testlock.rs` exists because a flaky test is
  worse than none: it teaches people to rerun instead of read. A test that calls
  `set_var`/`remove_var` on an `EGR_*` variable takes `testlock::env()` (writer,
  exclusive); a test that only *reaches* code that reads them — `quick::run`,
  `retain_tree`, `backend::select`, the worker's `orphan_check_every` — takes
  `testlock::env_shared()` (reader), because "reads" is a dependency on the
  writers. **The split is load-bearing:** five `locator_wiring_tests` hold the
  lock for 18.7 s / 5.7 s / … each, and an exclusive lock for readers doubled
  the suite (50 s → 101 s, measured twice); readers can share, so they do
  (68 s, 2026-11-24, all 15 previously unguarded tests now guarded).
- **Over the 35 KB cap:** none in `src/` or `crates/` (2026-11-26). Nearest:
  `crates/egr-core/src/daemon/worker.rs` 35,751 B,
  `crates/egr-proto/src/lib.rs` 35,606 B, `crates/egr-core/src/quick/mod.rs`
  35,072 B (768 B of headroom; split to 34,165 B on 2026-11-24 by moving
  `slice_words`/`dot`/`normalize` into `crates/egr-core/src/quick/slice.rs`, and
  grown back since). `crates/egr-gpu/src/gemma2_rt.rs` is 32,967 B. Watch:
  `crates/egr-core/src/quick/tests.rs` 33,559 B — new quick tests go in a NEW
  file under `crates/egr-core/src/quick/`.
- **Known open defects: the list is CLOSED (2026-11-23).** Everything that was
  here has landed — `socket_key` (deleted outright when the daemon became
  multi-model; the socket is one name per daemon, so the runtime suffix had
  nowhere to go), `index --force` (`986cd6b` — park is a RENAME after every
  fallible stage, restore on failure), `limits::accumulate` (`62050e7` — the
  detail triplet keeps the WORST cut, not the latest), `st.count()`
  (`0abc94f` — one count above the loop), unbuffered `finish_vectors_file`
  (`0f2152e` — BufWriter), `split_long_lines` (`b511c19` — O(n) per line) and
  the RoPE sizing (`0f9b815` — tables grow to the sequence forwarded: 6.3 MB
  for a 700-token forward against 1.6 GB at the 262144 ceiling, MEASURED in
  `gemma2_rope::tests`).
  One item on that list was **wrong, not fixed**: "the daemon score path
  bypasses `infer::score_all`'s attention budget" — `Scorer::score` IS the
  budgeting layer and `residents.rs` documents that trap. Verified empirically
  2026-11-23 before touching it; do not re-open it from the old note.
  The real defect next to it was the opposite shape and IS fixed (`e85e179`):
  the daemon swallowed truncation entirely — `RemoteScorer` dropped the count,
  `DaemonJudge` kept `Truncated::default()`, and the reply carried the
  resident's LIFETIME total so one oversized query poisoned every later
  caller. Measured: a 3,000-word query ranked at exit 0 through the daemon and
  refused at exit 1 in-process.
- **Open defects (2026-11-23, both reproduced on the binary):**
  **1. CLOSED (2026-11-24, `9e0e1ea`).** Was: `quick` ignored `--embedder` —
  stage 1 is hardcoded at
  `src/quick/mod.rs:616` (`potion::PotionEmbedder::open()`), and `quick` reads
  no backend at all (`grep -c 'cfg.backend' src/quick/mod.rs` = 0). The flag is
  `global = true`, so it appears in `quick --help` and is silently discarded.
  Measured: default vs `--embedder gemma` on the same query returns
  byte-identical hits and cosines (`chunker.rs` 0.7417 both), `embedder_load` 0
  in both. It is NOT wholly inert — it works with `--judge embedder` (gemma
  0.824 vs f2llm 0.4986, `embedder_load` 2428 ms) — so the silent case is
  precisely "`--embedder X` with the default judge". Same bug class as `line`
  vs `match.line`: a documented knob that quietly does nothing. The fix
  precedent is already in the tree: `EGR_EMBEDDER=hs1` exits 2 naming
  `--judge hs1`, so this should be a usage error naming `--judge embedder`.
  **RESOLVED:** an explicit `--embedder X` under a judge that cannot consume it
  is now a usage error (exit 2, both JSON and human) naming `--judge
  embedder`; a persisted `EGR_EMBEDDER`/config backend gets one stderr note
  instead (it is legitimate for `search`/`index`, so failing would break
  anyone who exports it), suppressed by `--quiet`. `--judge embedder
  --embedder X` and the default path are byte-identical to before.
  **2. CLOSED (2026-11-24, `f164bb1` + `7363f94`).** Was: the daemon had a
  single-model client handshake — `Ping` answered `cfg.model_id` alone, the daemon's own
  configured default, while `Residents` can hold several `(model_id, runtime)`
  pairs. `RemoteEmbedder::connect` requires
  `theirs == model_id` (`src/remote/embed.rs:118-122`), so a non-default model
  can never attach: measured, `--judge embedder --embedder gemma` against a
  live f2llm daemon printed "socket … serves model 'f2llm…', not 'gemma-2-q8…'
  — starting one", failed to spawn (bind is the mutex), and loaded gemma
  in-process at **2,428 ms** instead of attaching warm. The residency keying
  makes relaxing this safe — the request's `model_id` is the dispatch key, so
  a mismatched attach cannot write the wrong vector — but `index`'s swap gate
  must keep refusing a genuinely different model.
  **RESOLVED:** `Ping` now carries `servable` (every embedder identity the build
  could load, gated on the weights being on disk) and `residents` (what is
  loaded now); `RemoteEmbedder::connect` attaches when the requested
  `(model_id, runtime)` is advertised and refuses by name otherwise, falling back
  to strict equality against a pre-fix daemon. Verified live: gemma attaches to
  an f2llm-default daemon, no fallback line, `embedder_load: 0`, 179 ms warm;
  `status --fleet` shows one pid with two residents carrying their own runtimes.
  The swap gate is untouched (`src/store/mod.rs` not in the diff).
- **Judge input shape: CLOSED (2026-11-20, extended 2026-11-22).** Judge is hs1
  (default); rerank unit is `slice_words(body, 110)` (now in
  `crates/egr-core/src/quick/slice.rs`), overridable via `--rerank-slice-words` (`0` = whole
  chunk). Wider slices, whole-chunk, whole-file, MaxSim window picking
  (`--locator`, default OFF: pick CoREB 102/53 vs shipped 103/64), EviRerank
  packing, BM25 selection and **query-agnostic content-aware slicing** are all
  measured dead ends — evidence in `bench/window-locator-hs1/`. Do not re-open
  without a pre-registered gate.
  The content-aware slice (`PREREG_SLICE.md` `d3a8911`, `REPORT_SLICE.md`
  `cf195a1`) is the most instructive null: head60 + densest-50 scored 43/35
  against the shipped 45/36, yet it **worked** where it could engage — it moved
  `idx40` (the `USB disconnect` line at word 162) 15→12, exactly the failure it
  was built for. It lost because the effect is opposed: `idx45` 1→10 and
  `idx49` 1→13 are a dmesg record and a stack trace cut mid-frame, and the
  perfect lexical stratum broke 24/24→23/23. In a log-shaped chunk the repeated
  record structure at the top is what tells a cross-encoder what it is reading;
  spending the budget on "denser" lines spends the identity budget instead.
  The probe can barely answer the question: only 92 of 1,071 candidates (8.6%)
  exceed 110 words and only 7 of 50 queries have a relevant candidate long
  enough to slice at all.
- **`identifierish()`'s acronym branch is LOAD-BEARING — do not "fix" it
  (2026-11-23, measured).** An oracle audit flagged `interior_cap`
  (`route.rs:131-133`) as a false-positive generator because it fires on any
  all-caps token, so `how does TLS work` / `what is HTTP 502` / `is SSH enabled`
  route identifier-ish. That reading is wrong for this pipeline. I measured the
  one probe query it decides, `EGR2 calibration scales` (probe idx 30 →
  `store.rs`), on `probe/corpus` at k=25:

  | static-depth | bm25-quota | store.rs |
  |---|---|---|
  | 15 | 10 | **rank 1** |
  | 25 | 0 | ABSENT |
  | 25 | 10 | **rank 1** |
  | 40 | 0 | ABSENT |
  | 40 | 10 | ABSENT |

  The query is answered ONLY by the BM25 leg (`EGR2` is a literal token), and
  the NL route sets `QUOTA_NL = 0`, so routing it NL loses the answer outright —
  rank 1 to absent from the top 25. An acronym is a lexical token; the
  identifier route is the one that carries the BM25 quota, so routing
  acronym-bearing queries there is right and the acronym branch is the only
  clause that does it. **Deleting `interior_cap` costs a probe answer.** The
  defect is the doc comment (it files the acronym case under "mixed case"), not
  the predicate.
  The last row is the separate, real mechanism `nl_deep_enough` documents:
  depth 40 into a 28-slot union lets the static leg displace BM25 entirely.
  Of the probe's 50 queries, 13 route identifier-ish today; `interior_cap`
  ALONE decides exactly one of them (`EGR2 ...`), and `camel` already covers
  every other interior-capital case (`maxUnavailable`, `HashMap`, `localStorage`,
  `BeautifulSoup`).
- **Loader peak is the f32 staging tensor, and that is where it stops
  (2026-11-25).** `safetensors::read_f32_streamed` reads+converts in ≤16 MiB
  slices into ONE f32 buffer, so a large tensor no longer has a raw twin: hs1
  daemon `VmHWM` **955 → 810 MB**, ranking identical. The ≤500 MB goal is not
  reachable at the `Tensor::from_data` seam — 256000×384×4 = 393 MB f32 plus a
  ~279 MB baseline is a ~720 MB floor; going lower needs banded
  `Tensor::zeros` + `slice_assign` upload. Steady RSS unchanged (272 MB).
- **The port matches the binary on CoREB too, and today's top-1 is 66/120**
  (2026-11-26). `bench/coreb/quick_parity.py` runs the same 120 queries through both
  front ends: **112/120 found@10 and 66/120 top-1 on both**, zero disagreements in
  either direction, 118 of 120 responses byte-identical once `timings_ms` is
  removed. Two cosines differ in the 4th decimal on a rounding boundary
  (`float_precision`, named not dropped; ~2 of 1,200 printed values, which is what a
  ~1e-6 logit difference predicts).
  The banked `ship_cond_a1.json` says 64 top-1. Both moved queries are rank 2 → 1
  under burn and reproduce as 2 under `--infer-runtime ort`: the banked run predates
  the 2026-11-24 GPU-judge default, so the GPU judge is worth **+2 top-1** here.
- **The binary builds the transient FTS leg even when `bm25-quota` is 0** — measured
  44-69 ms on all 120 CoREB queries, with identical output. The port skips the build
  and is faster for it. A ~50 ms/query win sitting in the Rust `quick` path.
- **The probe's `45/48` is a REPLICA denominator, and the binary gives `46/49`**
  (2026-11-26). The Python `quick` port reproduces the binary exactly — 50/50
  queries at the same rank, identical top-10 lists, both sides **36/49 top-1 and
  46/49 found@10** — but not the banked 45/48, because
  `bench/window-locator-hs1/pools.json` was built by a potion replica whose union
  omits `lib/retry.rs` for idx 18 (`rel_in_union: []`), while the binary ranks that
  file 3rd. Three banked per-query ranks also differ and the binary agrees with the
  port each time. Quote `46/49` as the binary's number, `45/48` only as the
  replica's, and never as a target for the port.
- **Stage-1 union width: SHIPPED (2026-11-20)** — the one quality lever that
  won. NL queries (predicate: >6 words; `mixed_case` needs an interior capital
  — the old predicate misrouted every capitalised sentence to the identifier
  leg, so the NL defaults had never been active for prose) route to
  `static-depth 40` + `union-cap 40` when `n_chunks >= 2*union_cap`; small
  corpora keep 25/28 and their BM25 leg. CoREB found@10 103→112 (+9/−0,
  p=0.0039); probe unchanged 45/48. Commits `8286a4a`..`c4405ff`. Cost: ~1.6×
  judge time on large corpora (15→40 pairs).
- **Citations: SHIPPED (2026-11-19).** Every hit carries `quote`, `locator`,
  `stale`, `indexed_mtime`. `egr verify PATH:LINE --quote "…"` **shipped
  2026-11-24** (`crates/egr-core/src/commands/verify.rs`): reads the cited file and answers
  `{found, byte_offset, line, crlf, stale}`. Byte offsets, not char offsets; a
  deleted file is `found:false` + `stale:"deleted"` at exit 0 (a verification
  answer, not a failure); a citation that is not `PATH:LINE` is exit 2. Still
  open: live-file validation on the indexed `search` path.
- **`index --dry-run`: SHIPPED (2026-11-24), `crates/egr-core/src/commands/index_dry.rs`.** It
  reports files / chunks / bytes / `cached_vectors` / `est_seconds` and writes
  nothing: no store, no vectors, no `<root>/egr/`, no model load. The walk and
  the per-file filter are SHARED with the real run (`index::indexable`), so the
  counts cannot drift — measured identical on `probe/corpus` (42 files / 50
  chunks) and on `src/` (88 / 760, where the real run's `cache_misses: 760`
  proves the dry number is embeddings PERFORMED, not rows kept). `est_seconds`
  is the throughput model (`route::projected_seconds`), not a measurement, and
  tokenisation losses are not predicted (that needs the model). `--force
  --dry-run` is a usage error, exit 2.
- Open design work: sharded vector index (rewrite one shard per changed file),
  **multi-model
  daemon — IN FLIGHT (2026-11-20), Ray-directed: do not start a competing
  redesign.** One socket, lazily-loaded residents across both runtimes (ort CPU
  + burn GPU co-resident, cfg-gated), global serial queue preserved (SPEC
  §2.1), `Request::Score` so the hs1 judge stops paying ~820 ms in-process load
  per `quick` run, per-model idle timers.
- **Model seats:** index embedder = f2llm-80m-q8; a FRESH index runs it on
  burn (Vulkan) when the box can — 2.7× faster warm indexing, 413 MB host RSS
  at batch against ort's 1,097 MB — else ort with one stderr line, and an
  existing index keeps its recorded runtime (`meta.runtime`). `quick` judge = hs1
  cross-encoder (registry `Role::Scorer`, `open_scorer`, `ceremony::pair`) on
  the **GPU by default** since 2026-11-24 (`--infer-runtime ort` pins it back);
  static leg = potion-code-16M. Gemma-2-q8 serves the burn/GPU axis. Measured
  losers — do not re-audition without a new pre-registered gate: bekko-static
  (CoIR nDCG 0.4306 vs potion 0.5196), bekko-a25m (CoREB FAIL at native ctx),
  jina-reranker-tiny (6 top1 behind hs1), reason-32m (csn-python 0.693 vs
  0.993), LateOn-Code-edge (adversarial stratum .615 vs ettin .739).

## Cloned dependency source

Read-only clones under `.slim/clonedeps/repos/`; do not edit them.

- `huggingface__candle` — pure-Rust ML runtime. **Measured: unusable for our
  graphs** — `candle-onnx`'s eval has ~80 op handlers and no
  `LayerNormalization`, while the models we run have 27+ such nodes; it failed
  with a live error, not a guess.
- `sonos__tract` — Rust ONNX runtime, pure-Rust, relevant as an alternative
  execution path (its int8 ONNX route, not its Q4_0 blob route, is the one with
  integer kernels).
