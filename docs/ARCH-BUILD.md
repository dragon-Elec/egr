# Build architecture

The rule: **nothing recompiles that did not change.** Not "fewer minutes", not
"a faster profile". If a change forces a rebuild of something unrelated, the
architecture is wrong and gets changed.

## What causes it today

| cause | mechanism |
|---|---|
| one crate holds everything | touching the CLI relinks a 170 MB binary that statically contains burn, cubecl, ort, LLVM |
| feature flags reach dependencies | `burn-vulkan-full` changes the flags of burn/cubecl, so switching features invalidates their fingerprints and 20-30 min of compiles follow |
| static linking | link time scales with total code, not changed code |
| thin LTO | re-optimises the whole graph on every edit: 302 s against 4.8 s for `cargo check` |
| no shared cache | every worktree, branch and target dir recompiles the same crates |

None of these are fixed by a flag. They are all "one big unit" problems.

## Target structure

Process and crate boundaries follow the dependency boundaries. Feature flags
disappear, because the feature becomes a binary.

```
pyegr/                 Python front end: CLI, walk, chunk, ceremony, store,
                       search fusion, quick orchestration, MCP
      |  unix socket
egr-proto              wire types only, no heavy deps. Seconds to build.
   |         |
egr-daemon  egr-gpu    two binaries, one per dependency family:
   |         |         ort (f2llm, potion, hs1 ONNX)  /  burn+cubecl (Vulkan)
libonnxruntime.so      dynamic, loaded at runtime (ORT_DYLIB_PATH already
                       supported by our probes)
```

Rules that follow from it:

- **One binary per heavy dependency family.** `egr-gpu` links burn and cubecl;
  `egr-daemon` links ort. Editing ort-side logic never touches the GPU stack.
- **No Cargo features for backend selection in the shipped path.** A build
  produces both binaries or one, chosen by `-p`, not by a flag that rewrites
  dependency flags.
- **Dynamic ORT.** `libonnxruntime.so` is loaded at runtime. The binary drops
  from 41 MB to single-digit MB and the link stops copying the runtime in.
- **Python owns everything that does not call a model.** No compile, no link.
- **`sccache` is OFF, by decision (2026-11-26, `e8e4952`).** It wedged three
  times in one night and cannot cache crates built with `incremental = true` —
  exactly the dev profile. A shared `CARGO_TARGET_DIR` does the same job for
  dependencies without a wrapper process.
- **No LTO for development.** The `iterate` profile exists. Release builds may
  keep thin LTO; they are built once per release.
- **Incremental compilation on** for development crates. Disk is on
  `/media/ray/data`, not `/`.

## What each edit costs afterwards

| edit | what rebuilds | expected |
|---|---|---|
| CLI, orchestration, store, render | nothing | 0 s |
| `egr-proto` | that crate plus its two small dependants | seconds |
| daemon logic (ort side) | `egr-daemon`, links ort only | tens of seconds |
| GPU kernels or burn modules | `egr-gpu`, links burn/cubecl | minutes, rare |
| dependency version bump | that dependency, once, then the shared target dir holds it | minutes, once |

## Migration order

1. **Workspace split.** `egr-proto`, `egr-daemon` (ort only), `egr-gpu` (burn
   only). No Python yet, no behaviour change; both binaries must produce today's
   output. This alone kills the feature-switch rebuild.
2. **Shared `CARGO_TARGET_DIR`** in every lane, so no worktree pays a full
   dependency build. (Landed; `sccache` was tried and turned off — see the rule
   above and the shared-dir caveat under "Landed".)
3. **`lld`** as the linker, one config line.
4. **Dynamic ORT** (`libonnxruntime.so`), dropping the static copy from the
   binary. Probes already honour `ORT_DYLIB_PATH`.
5. **Python front end**, layer by layer, per `docs/MIGRATION-PYTHON.md`.

Steps 1-3 are pure build work and change nothing observable. Step 4 changes
packaging. Step 5 is the port.

## Landed 2026-11-26: the five-crate split

The split is merged, not a branch. What exists, and how it differs from the target
above:

```
egr-proto   wire types + frame codec          (anyhow only)
   |
egr-core    chunker, ceremony, store, search, quick, commands, daemon
   |        supervisor, remote client, registry metadata, ort models
   +--> egr-gpu   LIB + BIN: burn + CubeCL judge, gemma-on-burn, safetensors,
   |             and the daemon binary (`serve`, `--oneshot`, `--check-burn`)
   |
  egr       argv + dispatch, links CORE ONLY; `serve`/`--check-burn` exec
            `egr-gpu`; `quick`'s judge spawns `egr-gpu serve` and falls back to
            `egr-gpu --oneshot` only when that spawn cannot happen
```

| claim | today (measured 2026-11-26) |
|---|---|
| `egr-gpu` is the only burn artifact | 179 MB with the fused+autotuned stack; the front end is `src/main.rs` + `src/cli.rs`, 28,886 B, and links `egr-core` only |
| `egr-daemon` | **DELETED 2026-11-26** — it was an empty placeholder, and `serve` has to live where burn is (`egr-gpu`) |
| crates declaring a Cargo feature | none; the GPU family is a plain `egr-gpu` dependency, chosen by `-p` |
| `iterate` | `cargo check -p <crate>` 0.2-2.5 s; a profile build is seconds once populated; a one-file `release` edit is 9m55s (`user 9m34`) |
| `sccache` | OFF (`e8e4952`): three wedges in one night, and it cannot cache the incremental profile |

No end-to-end `iterate` wall-clock is banked; its numbers are its flags (lto off,
incremental on, our crates at opt-level 1). One daemon today, not two: `egr-gpu`
holds every resident behind one socket, so the two-daemon note under "What this
costs" is the target's. `pyegr/` is not yet the front end — the port order is
`docs/MIGRATION-PYTHON.md`.

The shared target dir is safe for dependencies, not for members at different
commits. One lane's `cargo check` failed on an `egr-proto` rmeta another commit
built (`Response::Stats` had no `vram_mb`), and a test binary carried a third
worktree's `EGR_REPO_ROOT`: cargo reuses member artifacts by mtime across
checkouts. Anything you will quote must come from a target dir only your tree has
used since its last edit — `cargo clean -p egr-core -p egr-proto`, or a private
`CARGO_TARGET_DIR`. Exploratory `cargo check` can share.

## What this costs

Two daemons instead of one, so a `quick` call may need both sockets alive: the
static leg on ort, the judge on GPU. That is a real complication and it is
accepted, because the alternative is recompiling Vulkan every time we touch ort
logic.

A Python front end means packaging and a start-up cost of 25-40 ms. Accepted:
`quick` runs at 300-600 ms today.

Losing the single binary is already accepted (AGENTS.md).
