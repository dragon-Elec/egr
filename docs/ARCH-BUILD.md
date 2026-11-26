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
- **`sccache` for the Rust that remains.** Keyed by crate + flags + toolchain, so
  a fresh worktree, a branch switch or a new target dir is a cache hit instead of a
  rebuild. This is what removes the "20 minutes of anstream" class of waste.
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
| dependency version bump | that dependency, once, then sccache holds it | minutes, once |

## Migration order

1. **Workspace split.** `egr-proto`, `egr-daemon` (ort only), `egr-gpu` (burn
   only). No Python yet, no behaviour change; both binaries must produce today's
   output. This alone kills the feature-switch rebuild.
2. **`sccache` + shared `CARGO_TARGET_DIR`** in every lane, so no worktree pays a
   full dependency build. (`AGENTS.md` mandates both.)
3. **`lld`** as the linker, one config line.
4. **Dynamic ORT** (`libonnxruntime.so`), dropping the static copy from the
   binary. Probes already honour `ORT_DYLIB_PATH`.
5. **Python front end**, layer by layer, per `docs/MIGRATION-PYTHON.md`.

Steps 1-3 are pure build work and change nothing observable. Step 4 changes
packaging. Step 5 is the port.

## Landed 2026-11-25: the five-crate split

What exists now (branch `fix/split`), and how it differs from the target above:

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

- **`egr-daemon` is still a placeholder.** Ort models are still inside
  `egr-core`; the daemon binary itself is `egr-gpu`'s, because `serve` must be
  able to load BOTH runtimes from one socket (SPEC §2.1) and only that binary
  links burn.
- **`burn-vulkan-full` no longer exists as a feature.** The GPU family is a
  plain dependency of `egr-gpu`; the backend is chosen by building `-p egr-gpu`.
  No crate in this workspace declares any feature now.
- **Python is not yet the front end.** `pyegr/` exists and the port order is in
  `docs/MIGRATION-PYTHON.md`; the binary in this workspace is still the oracle.
- **The static-link relink is GONE (2026-11-26).** `egr` no longer links
  `egr-gpu`: an argv edit rebuilds the front end in seconds, and the 179 MB
  Vulkan/ORT artifact is rebuilt only when the daemon or a model file changes.
  Measured numbers are in the lane report that landed this (`fix/serve-split`).

## What this costs

Two daemons instead of one, so a `quick` call may need both sockets alive: the
static leg on ort, the judge on GPU. That is a real complication and it is
accepted, because the alternative is recompiling Vulkan every time we touch ort
logic.

A Python front end means packaging and a start-up cost of 25-40 ms. Accepted:
`quick` runs at 300-600 ms today.

Losing the single binary is already accepted (AGENTS.md).
