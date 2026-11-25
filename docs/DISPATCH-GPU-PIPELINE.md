# DISPATCH — the GPU-pipeline leaks: invisible daemons, no VRAM truth

Self-contained. Read `AGENTS.md` first; it outranks this file.

Repo: `/media/ray/data/maintainance/basic-RE/egr`, branch `master`.

---

## 0. Why this exists

Ray saw VRAM reach **6-7 GB of 8 GB** and asked what did it. The measurement says
no single process misbehaves — **one daemon is flat at ~880 MB VRAM** and releases
it fully on exit. The 6-7 GB was *several daemons coexisting*, and the reason that
can happen unnoticed is the defect this dispatch fixes.

Measured 2026-11-25 on the RX 580:

| | value |
|---|---|
| desktop baseline, zero egr processes | 664 MB |
| one daemon serving k=3 | 1,540 → **daemon = 876 MB** |
| then k=8 / k=40 / whole-chunk k=20 on the same daemon | 1,540 / 1,541 / 1,546 → **flat** |
| daemon killed | back to 664 |
| daemon RSS idle | 295 MB (`VmHWM` 815, the load spike) |

So: no leak, no ratchet, no growth with query depth. **Seven daemons is 6.6 GB.**

---

## 1. Defect A — orphan daemons are invisible and un-reaped

`tests/serve.rs` and `tests/gpu_refusal.rs` spawn real daemons on **private
sockets** (each sets its own `XDG_RUNTIME_DIR`). `gpu_refusal` starts one with
`--infer-runtime burn`, i.e. ~880 MB of VRAM.

Cleanup is *best effort*:

```rust
let _ = Command::new(exe()).args(["serve", "--stop", "--socket"]).arg(&sock)…;
```

If that stop fails — daemon busy, socket gone, process wedged — the daemon
survives holding ~295 MB RSS + ~880 MB VRAM, and **nothing can list it**:
`status --fleet` scans only the default directories, so a daemon on
`$XDG_RUNTIME_DIR`-private or `/tmp/...` is invisible.

Proof it happens: `/tmp/opencode/t1c.sock` was still on disk from an earlier run
when this was written. `let _ =` on a `Result` is also a standing violation of
constraint 6 ("no silent failures").

### Fix A1 — kill by pid, never by asking

Give the test fixtures a `Drop` guard that holds the child's `Child` handle and
does `child.kill()` + `child.wait()`. A stop *command* whose failure is discarded
is not cleanup. If a `serve --stop` is still useful for graceful shutdown, keep it
**and** the guard — the guard is what guarantees the pid is gone.

### Fix A2 — make orphans findable

Two halves, both in `src/`:

1. **`status --fleet` reports VRAM per daemon.** The number is per-process in
   `/proc/<pid>/fdinfo/*`, key `drm-total-vram` (AMD exposes `drm-memory-vram` too
   — handle both, sum the distinct keys, and say "unavailable" rather than 0 when
   neither is present; an unreadable counter must not read as zero).
2. **Scan the temp roots**, not just the default dirs: the suite creates
   `XDG_RUNTIME_DIR` variants under `/tmp`. Keep the scan **bounded and
   explicit** — a fixed list of parents (`$XDG_RUNTIME_DIR/egr`, `/tmp/opencode`,
   `/tmp`) with a filename filter `*.sock`, and skip entries that cannot be a
   daemon rather than walking the filesystem.

Do **not** add a registry file or a PID file to track daemons. The socket *is* the
registry (SPEC §2.1): if you cannot reach it, it is not a daemon. The fix is to
look in more places, not to duplicate state.

### Fix A3 — remove stale socket files we leave behind

A killed daemon leaves its node. `serve` already handles a stale node on bind;
this is the *other* direction — the test fixtures should unlink their own socket
path in the same `Drop`, so `/tmp` does not accumulate them.

---

## 2. Defect B — VRAM is invisible everywhere

`grep -rn vram src/` returns **zero hits**. Consequences: `status --fleet` cannot
report it (A2), a daemon cannot budget it, and no test can assert it.

Minimum viable truth: a `vram_mb` field on the fleet entry (per A2), plus the same
number in the daemon's own `status --json`. Report **current** and, if cheap,
**peak** — a single read is not a peak, and the peak is what fills the card.

---

## 3. Defect C — nothing caps the VRAM pool (do this last, and only if asked)

`cubecl`'s `MemoryConfiguration::Adaptive` holds pages sized to the largest
allocation ever served. Measured 876 MB on real queries and ~1.76 GB at the 28×700
indexing shape. On a shared 8 GB card that is a real constraint with no knob.

A `--max-vram` eviction/refusal policy is the eventual answer, but **a previous
investigation found burn 0.22.1's `Device::vulkan()` takes no pool arguments**, so
it may require hand-building the wgpu runtime. Do this only if A and B land with
time to spare; the honest deliverable otherwise is the measured number and the
reason it is not capped.

---

## 4. Acceptance

1. A test that spawns a daemon, kills the *test process's* child, and asserts no
   process remains — and a second test asserting the `Drop` guard fires on panic
   (spawn, `panic!`, check).
2. `status --fleet` on a tree with a daemon in a temp XDG dir **finds it**, and
   prints a non-zero VRAM figure that matches `/proc/<pid>/fdinfo` to within a
   few MB.
3. No socket files left under `/tmp` by a full suite run.
4. Suite green, zero warnings, file caps respected.
5. Report: the before/after of `status --fleet` output, and the VRAM number read
   two ways (our field vs `/proc`) so the field is shown to be honest.

---

## 5. Local rules that cost afternoons

- Every cargo invocation under the shared lock + sentinel:
  `flock /tmp/opencode/egr-build.lock python3 bench/tools/sentinel.py --ceiling-ram 1700 -- timeout 1800 env -u ORT_DYLIB_PATH CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 cargo test --release`
- `CARGO_BUILD_JOBS=2` (4 only at ≥6 GB available). Never leave it unset: cargo
  takes `nproc` = 12, and two `egr`-crate rustcs is ~2.3 GB.
- Tests that touch `EGR_*` take `testlock::env()` (writer) or `env_shared()`
  (reader) — see `src/testlock.rs`; the reader/writer split is load-bearing
  (exclusive-for-readers doubled the suite, 50 s → 101 s).
- `src/main.rs` is ~23 KB and `src/quick/mod.rs` ~34.9 KB (908 B headroom). Fleet
  output lives in `src/commands/status*.rs`; check the cap before growing it.
- Never `rustfmt`/`cargo fmt` over the tree: `probe/corpus/**` is the measurement
  fixture and reformatting it moves every banked number.
- Do not touch `Cargo.toml` unless a release lane asks; do not stage the untracked
  `bench/static-compare/`, `bench/coreb-gate/`, `src/bin/`, or the `bench-tools`
  hunks.

---

## 6. How to measure VRAM honestly

```bash
# whole card (includes the desktop — subtract the idle baseline)
cat /sys/class/drm/card*/device/mem_info_vram_used

# per process — this is the one a fleet field must match
awk '/^drm-(total|memory)-vram:/{s+=$2} END{print s/1048576" MB"}' /proc/<pid>/fdinfo/* 2>/dev/null
```

Always state both, and state whether the daemon was idle or serving. A cold daemon
number is a load transient, not steady state.
