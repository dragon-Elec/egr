# egr 0.9.1 — frozen 2026-11-26

A known-good build, kept so the working tree can keep moving. `run` executes these
binaries; `./egr` at the repo root keeps executing whatever was compiled last.

| | |
|---|---|
| commit | `f30e696` (tag `v0.9.1-split`) |
| built | 2026-11-26 16:42, `cargo build --release --workspace` |
| profile | release, `lto = "thin"` |
| `egr` | 41,249,488 B, sha256 `b99a6faf…c60e25895d` |
| `egr-gpu` | 176,251,400 B, sha256 `47bf0886…ef54e54c3` |
| Rust gate | 363 passed, 0 failed, 6 ignored |
| Python gate | 399 passed, 16 skipped; `ty` clean |

## What is in this build

Four crates: `egr-proto` (wire), `egr-core` (chunk/ceremony/store/search/quick/daemon
client), `egr-gpu` (burn + CubeCL, and the `egr-gpu` binary), thin root `egr`. The
front end links no burn; `serve` and `--check-burn` exec `egr-gpu`; `quick`'s judge
spawns a daemon and falls back to `egr-gpu --oneshot`.

Models resolve `EGR_MODELS_DIR` → the checkout → `$XDG_DATA_HOME/egr/models` → a named
refusal. `quick` citations carry `quote`, `locator` and `stale`; the judge field carries
the artifact identity (`hs-rerank-1:<blake3>:<blake3>`).

## Run it

```sh
releases/0.9.1/run --version
releases/0.9.1/run quick "where are chunk boundaries decided" probe/corpus --json
```

## How this directory works

- `bin/` is **gitignored**. 218 MB of binaries do not belong in git; rebuild and copy
  them when a release is cut, and the manifest records the hashes so a copy can be
  proven identical.
- `MANIFEST.md` and `run` **are** tracked: the release is a fact in history, not a
  folder someone has to remember.
- Cutting a new release: copy the built pair into `releases/<version>/bin/`, write a
  manifest beside it, commit both, and leave the old one in place — old releases are
  cheap to keep and are the only way to answer "did this used to work?".

## What this release cannot do

`--locator pick|maxsim-rrf` is implemented but a measured regression on CoREB
(111/120 found vs 112, and 60 top-1 vs 64), so it stays off by default. Depth 50 reaches
115/120 but is not shipped (cost, not correctness). `search`/`index` with
`--no-daemon` are refused by name — `egr-gpu --oneshot` serves `Score` only.
