# DISPATCH — egr remaining work

**Read this whole file before touching anything.** It is the only hand-off: a
fresh agent with no session context can pick up any task below and finish it.

- Repo: `/media/ray/data/maintainance/basic-RE/egr`
- Contract: `AGENTS.md` (read it second — it outranks this file where they differ)
- Shipped version: **egr 0.8.0**, installed at `~/.local/bin/egr`
- Suite baseline: **258 passed / 0 failed / 3 ignored** (bin) + **34** (integration), zero warnings

---

## 0. What egr is, in five lines

A single static Rust binary that does hybrid BM25 + vector semantic search over
arbitrary text on disk (source, logs, CSVs, minified bundles, prose). One daemon
process (`egr serve`) holds the models and schedules all embedding/scoring; a
unix-socket `bind()` is the mutex, so one process per socket by construction.
Models come from a registry with two independent axes — which model, which
runtime (ort CPU, or burn for a GPU). `quick` is the no-index path: a static
filter proposes candidates, a cross-encoder judge (`hs1`) orders them.

---

## 1. Hard rules — every one of these has already cost an afternoon

### Memory and builds

```bash
# The sentinel's --ceiling-ram is a RESERVE, not a budget. Default 2.5 GiB is
# correct: it means "keep 2.5 GiB available for everything else, the child may
# use the rest". Do not pass it unless you have a reason.
free -m | awk '/^Mem:/{print $7}'        # available MB
pgrep -c rustc                            # must be 0 before you start
pgrep -af 'egr serve'                     # a loaded model changes the arithmetic
```

- **Start gate = reserve (2,560) + this build's peak**: ≥ 4,400 MB for a
  CubeCL/SPIR-V build (1,852 MB rustc), ≥ 3,800 MB for a plain rebuild
  (1,150 MB), ≥ 4,600 MB for the full test binary (2,000 MB).
- **`CARGO_BUILD_JOBS` is 2, not 1.** Single-job builds of this tree take 20+
  minutes and Ray has called that out twice. Formula:
  `jobs = clamp(1, 4, (avail_mb - 800) / 1200)` — 2 at 3-4.5 GB, 4 at 6 GB,
  1 only below ~2.4 GB.
- **Every cargo invocation goes through the lock and the sentinel:**

```bash
flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py -- \
  timeout 900 env -u ORT_DYLIB_PATH \
  CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_DEBUG=0 \
  cargo test --release
```

- **`ORT_DYLIB_PATH` MUST be unset.** It points at a stale 1.24 dylib while the
  crate statically links ORT 1.31.
- **Exit 137 = the sentinel killed it.** Stop and report. Never retry with
  squeezed flags.

### Code discipline

- **Never `rustfmt` / `cargo fmt` over the tree.** `probe/corpus/**` is the
  measurement fixture: reformatting it moves chunk boundaries and silently
  invalidates every banked number (45/48, the depth-gate table, the slice
  nulls). `src/` and `tests/` are already clean — leave formatting alone.
- **File cap 35,840 B per source file.** Currently closed or near: `src/main.rs`
  35,626 · `src/quick/mod.rs` 34,932 · `src/proto.rs` 34,688 ·
  `src/daemon/residents.rs` 31,602. Split at a natural seam; do not append.
- **Zero build warnings.** A new warning is a bug.
- **No silent failures.** No `.ok()`, no `let _ =` on a `Result`, no silenced
  `.flatten()`. Propagate, or count-and-name it in telemetry.
- **Debug logs are written WITH the code**, in the same edit: every non-obvious
  branch (fallback, retry, race guard, clamp) gets an `eprintln!` naming the
  values that decided it. stderr only, never stdout (stdout is the JSON
  contract), suppressed by `--quiet`.
- **One concern per commit.** `git diff --cached --stat` before each; stage only
  your own files; never `git add -A`. Commit WIP early — lanes here have died
  mid-flight and lost work.
- **Tests that read or write `EGR_EMBEDDER` / `EGR_NO_DAEMON` / `EGR_SOCKET`
  must hold `testlock::env()`** (`src/testlock.rs`). Several existing ones do
  not, and they flake under parallel test threads.

### Do not touch

`Cargo.toml`'s `bench-tools` feature, its `[[bin]] static-bench` block, and
`src/bin/**` are another lane's uncommitted work — leave them, do not stage
them. `src/store/mod.rs`'s swap gate, `src/quick/route.rs`'s `interior_cap`
expression, and the `--locator` arms are all settled (see §4).

---

## 2. State — what already landed (2026-11-23/24)

### Judge on GPU: done and measured

**The judge runs on burn + Vulkan, daemon-served, and beats ORT on both axes.**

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

Numerics gate: logit cosine **0.9999937**, ranking **24/24 EXACT**, on both flex
and Vulkan. The 7.6e-2 logit delta is the ONNX shipping `tok_embeddings` as
uint8 (scale 0.003405, zp 113) against our F16 safetensors — burn is the
*higher-precision* side.

Build/run the GPU arm:

```bash
CARGO_TARGET_DIR=/media/ray/data/scratch/egr-target \
  cargo build --release --features burn-vulkan-full          # ~10-20 min first time
EGR_BURN_DEVICE=vulkan /media/ray/data/scratch/egr-target/release/egr \
  quick "<query>" src --k 8 --json --infer-runtime burn
```

It must announce `[burn] backend: vulkan (fused + autotuned GPU)`. A silent flex
fallback makes every number worthless.

### Multi-model daemon: works

`Ping` carries `servable` (every embedder identity the build could load, gated on
the weights being on disk) and `residents` (what is loaded now).
`RemoteEmbedder::connect` attaches to anything advertised and refuses by name
otherwise, falling back to strict equality against a pre-fix daemon. Verified:
gemma attaches to an f2llm-default daemon — zero fallback lines,
`embedder_load: 0`, and `status --fleet` shows **one pid with two residents** on
their own runtimes.

### Recently fixed (do not re-fix)

`e85e179` daemon truncation · `0f9b815` RoPE tables 1.6 GB → 6.3 MB ·
`da3e12d` `maxsim-rrf` slot coordinates · `9e0e1ea` `--embedder` scope ·
`8030abd`/`112e957`/`d143501`/`efe0173` routing + census · `58dc894` resident
runtime on the wire · `42c503c` release 0.8.0 · `f164bb1`+`7363f94` multi-model
attach · `fab3ef2` sentinel reserve · `48fa46e` tune-cache root.

---

## 3. Tasks — do them in this order

Each task is a unit: one commit (or a written report if it ends in "not
fixable"). Do not bundle two into one commit.

### T1 — the GPU judge pays ~3.5 s on the first call per daemon start

**Symptom (measured, reproducible):**

```
fresh daemon, cache present : judge 3,461-3,992 ms
steady state                : judge 265-276 ms
first-ever run (cold Mesa)  : 20.7 s
```

**Already tried, partially worked:** `48fa46e` gives cubecl's stores a home
(`$XDG_CACHE_HOME/egr/cubecl`, via `environment::set_root` + `activate` before
the first device). The cache IS written (~8 KB), and the first-ever run went
from ~15-20 s to ~3.5 s — but **3.5 s of per-process work remains**.

**Do this: attribute it before changing anything.**
- 122 Mesa shader-cache files were written during the same window, so the
  leading candidate is **first-use kernel compilation**, not queued tuning.
- `cubecl-environment` also exposes a `bundle` module: "ship pre-warmed autotune
  and compilation caches" — `bundle().save(path, BundleFormat::Sqlite)` then
  `environment::load` / `bundle::import` on the target. That would remove the
  cost on the very first run, not just subsequent ones.
- Verify any claim against the **pinned registry sources**
  (`~/.cargo/registry/src/*/cubecl-runtime-0.11.4`, `cubecl-environment-0.11.4`,
  `burn-cubecl-0.22.1`, `burn-wgpu-0.22.1`), NOT the 0.23-dev clone in
  `bench/runtime-docs/tracel-ai_burn` — different layout, different enums.

**Acceptance:** a fresh daemon's first `quick` call is under 1 s of judge time,
or a report saying exactly what the residual is and why it cannot be removed.
Steady state and ranking unchanged. One stderr line saying whether the cache was
hit or built (suppressed by `--quiet`).

### T2 — `set_var` without the test lock (mechanical, low risk)

Several tests mutate process-global env without holding `testlock::env()`:
`src/quick/tests.rs` and `src/quick/locator_wiring_tests.rs` are known, there may
be more (`grep -rn 'set_var("EGR_' src/`). Two lanes have seen them fail in
parallel runs on tests they never touched. Not reproduced in 5 consecutive full
parallel runs, so it is latent, not chronic.

**Acceptance:** every test that reads or writes those variables takes the guard
for the whole body that depends on it; the suite passes 5 consecutive times.

### T3 — the 56-79 chunk band is unmeasured

`plan_with` now decides `deep` against the cap it selects, so the threshold is
**80** (was 56 by mistake). A 56-79 chunk corpus therefore runs depth 25 / cap 28
instead of depth 40 / cap 40. That is the direction the measurements support —
the probe (50 chunks) measured depth 40 as 44/48 vs 45/48, harmful — but
**nothing has been measured between 50 and CoREB's ~900**.

**Build a ~60-chunk tree whose answers sit at static ranks 20-40** (do not modify
`probe/corpus`), run the 50 probe queries at both configurations with the real
binary, and report found@10 / top1 / MRR. Write a small python scorer; SPEC §14.6
allows Python for harnesses. Label it a replica if it is one.

**Acceptance:** a table, and a yes/no on whether 80 is the right boundary.

### T4 — decide whether the GPU judge becomes the default (value: high)

Right now `--infer-runtime burn` plus a `burn-vulkan-full` binary is opt-in.
Everything needed to justify a default is measured except one thing: what a
*stock* build does when the card is absent. Options are (a) default to burn when
the binary has the feature and a Vulkan device opens, else ort; (b) keep opt-in.
Either is defensible; a **flip needs a fallback that is loud, not silent**, and a
`--infer-runtime ort` that pins the old path.

**Acceptance:** a short written recommendation with the failure modes named, and
if you flip it, the fallback tested on a build without the feature.

### T5 — `egr verify` (older backlog, high user value)

`quick`/`search` emit `quote`, `locator`, `stale`, `indexed_mtime` per hit, but a
consumer still cannot check a citation against live bytes. Add a subcommand:
`egr verify --root R PATH:LINE --quote "…"` → `{found, byte_offset, line, crlf,
stale}`. Verification belongs in the binary (Rust), never in the MCP shim: the
path-resolution and CRLF semantics live in `src/store/chunks.rs`.

**Acceptance:** unit tests for found / not-found / CRLF / file-deleted / line
past EOF; JSON envelope per constraint 10; ~2 ms on a small file.

### T6 — `status --check` staleness reporting

`status` reports what is indexed; it cannot say an index has drifted. Report
per-file `changed`/`deleted`/`unknown` counts by comparing stored `mtime`+`size`
against the live tree — the same tuple `src/freshness.rs` already computes per
hit. A read must not create state (constraint 7).

**Acceptance:** counts in `status --json`, zero writes to `<root>/egr/`, and a
refusal (not a crash) when the root has moved.

### T7 — `index --dry-run` (smallest of the set)

Walk, chunk and report what *would* be embedded (files, chunks, bytes,
estimated seconds, cache hits) without writing. Reuse the existing projection in
`src/quick/route.rs::projected_seconds` and the census in `src/quick/mod.rs`.

**Acceptance:** byte-identical file/chunk counts against a real `index` on the
same tree; zero bytes written.

---

## 4. Things that look like bugs and are NOT — do not "fix" these

- **`interior_cap` fires on acronyms**, so `how does TLS work` routes
  identifier-ish. **Correct and measured.** The probe query `EGR2 calibration
  scales` is answered only by the BM25 leg, and the NL route sets
  `bm25_quota = 0`, so removing the clause turns a rank-1 answer into a miss
  (table in `AGENTS.md`).
- **`--locator pick` and `--locator maxsim-rrf` are default-OFF** because they
  measured as losses. `maxsim-rrf`'s coordinate bug is fixed; the arm is still
  not a win.
- **Wider slices, whole-chunk, whole-file input, EviRerank packing, BM25
  selection, content-aware slicing** are all measured dead ends. Evidence in
  `bench/window-locator-hs1/`.
- **`quick`'s `legs.vector` is the potion static leg**, while `search`'s is the
  f2llm cosine against the stored index. Same field name, different model — not
  a bug.
- **The human fleet line prints `2 resident`** (no plural). Cosmetic, pre-existing.
- **`bench-tools` / `src/bin/` in `Cargo.toml`** are another lane's uncommitted
  work.

---

## 5. Report format — lead with numbers

1. What you changed, one line per commit.
2. The measurement that proves it (before → after, or the table).
3. Suite: exact passed / failed / ignored and the warning count.
4. What you could **not** do, with the evidence, and what would settle it.

If a premise in this file is wrong when you read the code, **stop and quote the
lines** instead of patching a wrong premise. A refuted premise is worth more than
a green report that skipped a step.

---

## 6. Definition of done for the hand-off

- Every task above is either landed with a measurement, or closed with a written
  reason and the evidence.
- `AGENTS.md`'s defect list matches reality — a stale entry is a bug of the same
  severity as stale code (two were found stale on 2026-11-24 *after* being fixed).
- `SPEC.md` and `CLI.md` describe what the binary does. Where they disagree with
  the code, that is a finding: report it, do not silently follow one.
- Suite green, zero warnings, tree clean apart from the foreign work named in §1.
