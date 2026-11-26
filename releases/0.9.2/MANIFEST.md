# egr 0.9.2 — frozen 2026-11-26

A known-good build, kept so the working tree can keep moving. `run` executes these
binaries; `./egr` at the repo root keeps executing whatever was compiled last.

| | |
|---|---|
| commit | the tip of master when this was written (`dd776f6` or later — see `git log releases/0.9.2`) |
| built | 2026-11-26 23:54, `cargo build --release --workspace`, 3 jobs, 3m56s |
| profile | release, `lto = "thin"` |
| `egr` | 41,267,704 B, sha256 `773246deb5a5f5f3069c82aaa3a25b2477f9d2b89b10ceabd46a70b5577b68fb` |
| `egr-gpu` | 176,267,320 B, sha256 `05a0224fc4f132d95b76fd43262a8712faaa2f63346089861f3c955355fb9ada` |
| Rust gate | 278 lib + all integration targets, 0 failed, 3 ignored (from a cleaned member state) |
| Python gate | 399 passed, 16 skipped; `ty` clean |

## What this release adds over 0.9.1

- **`egr-gpu --oneshot` serves `Embed` as well as `Score`** — a front end with no
  daemon can now embed, which is precondition #1 of `docs/REMOVAL-rust.md`.
- **`pyegr --no-daemon`** works end to end: static filter in-process, judge in a
  one-shot child. Cost, measured: 5,281-7,084 ms per query against 197 ms warm.
- **`fleet` and `gpu_refusal` tests are green again**, and the sandbox reaps daemons
  started on explicit `fleet/*.sock` sockets.
- **`tests/serve.rs` split** (44,465 B → five files, largest 20,434 B). No file in
  the tree is over the 35,840 B cap.
- **`egr-daemon` deleted** — it was one comment line the docs called a component.
- **A real test race fixed**: chunker tests took a private `ENV_LOCK` while the
  ceremony digest test held `testlock::env()`, so `document_digest_tracks_ceremony_knobs`
  failed intermittently on a foreign write. All env writers now share one lock.

## Run it

```sh
releases/0.9.2/run --version
releases/0.9.2/run quick "where are chunk boundaries decided" probe/corpus --json
```

## How this directory works

- `bin/` is **gitignored**. 218 MB of binaries do not belong in git; rebuild and copy
  them when a release is cut, and the manifest records the hashes so a copy can be
  proven identical.
- `MANIFEST.md` and `run` **are** tracked: the release is a fact in history, not a
  folder someone has to remember.
- `run` pins the four paths that would otherwise escape the checkout: `EGR_MODELS_DIR`,
  `EGR_GPU_BIN`, `EGR_SOCKET` into `<repo>/.run/`, and `XDG_CACHE_HOME` into
  `<repo>/.cache/`. Verified: a `quick` call from this directory creates no
  `/run/user/$UID/egr` and writes its CubeCL tune cache under `<repo>/.cache/egr/`.
- Cutting a new release: copy the built pair into `releases/<version>/bin/`, write a
  manifest beside it, commit both, and leave the old one in place — old releases are
  cheap to keep and are the only way to answer "did this used to work?".

## What this release cannot do

`--locator pick|maxsim-rrf` is implemented but a measured regression on CoREB
(111/120 found vs 112, 60 top-1 vs 64), so it stays off by default. Depth 50 reaches
115/120 but is not shipped (cost, not correctness). `pyegr`'s `search`/`index` still
refuse `--no-daemon` by name; the Rust front end honours it.
