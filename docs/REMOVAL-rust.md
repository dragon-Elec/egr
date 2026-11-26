# Removing the duplicated Rust at 1.0.0-rc1

Ray, 2026-11-26: *"when we reach version rc1 (1.0.0) make sure that the rust code is
cleaned up, we don't want legacy code lingering around forever."*

This is the plan, with the precondition that makes it safe. It is deliberately **not**
done today, because the Rust front end is the oracle every parity test compares against.

## What is duplicated, and what must stay

37,268 lines of Rust today; 10,698 of Python. Python owns the whole front end, and Rust
still implements the same product. The overlap:

| layer | lines | Python counterpart |
|---|---:|---|
| `egr-core/src/quick` | 5,206 | `pyegr/quick*.py`, `locator.py`, `potion.py` |
| `egr-core/src/commands` | 3,318 | `pyegr/commands/` |
| `egr-core/src/store` | 2,503 | `pyegr/store.py`, `vectors.py` |
| `egr-core/src/remote` | 2,145 | `pyegr/daemon.py`, `wire.py`, `oneshot.py` |
| `egr-core/src/judge.rs` | 729 | `pyegr/quick_run.py` (judge seat) |
| `egr-core/src/search.rs` | 677 | `pyegr/search.py` |
| `egr-core/src/chunker.rs` | 604 | `pyegr/chunker.py` |
| `egr-core/src/limits.rs` | 582 | `pyegr/limits` behaviour inside chunker/index |
| `egr-core/src/backend.rs` | 581 | `pyegr/daemon.py` selection |
| `egr-core/src/ceremony.rs` | 565 | `pyegr/ceremony.py` |
| `egr-core/src/config.rs` | 500 | `pyegr/cli.py` defaults + env |

**~17,400 lines removable (46%).**

Stays, because Python has no equivalent and should not get one:

| layer | lines | why |
|---|---:|---|
| `egr-gpu` | 5,762 | burn/CubeCL model runtimes; no Python path to a Vulkan judge |
| `egr-core/src/daemon` | 4,505 | the process that owns sessions; the wire protocol's other half |
| `egr-core/src/models` + `infer` | 2,719 | registry, ORT sessions, tokenizers |
| `egr-proto` | 1,646 | the frame codec both sides speak |
| root `src/` (`main.rs`, `cli.rs`) | 659 | argv surface of whichever binary remains — see below |

## Precondition, not a checklist to skip

`egr-gpu --oneshot` currently serves `Score` only. Python's `search` and `index` need an
**embedder**, which today comes from a daemon or from Rust's in-process ORT. Deleting the
Rust layers before an `Embed` arm exists would leave those verbs with no model at all.

So the order is:

1. `egr-gpu --oneshot` serves `Embed` as well as `Score` (lane `fix/oneshot-embed`).
2. `pyegr` uses it for `search` and `index` when no daemon is running.
3. **Every verb runs with no `egr` binary on PATH and no daemon**, and matches the
   committed goldens (`tests/fixtures/*`, `bench/*/results/*`). This is the gate.
4. Only then delete the table above, in one commit per layer, `cargo check --workspace`
   clean between each.
5. Decide what the `egr` binary becomes: either delete the root package entirely (then
   `serve`/`--check-burn` live only in `egr-gpu`, and the CLI is `pyegr`), or keep it as a
   thin `serve`-only shim. Write the decision down before deleting anything.

## Why the gate cannot be skipped

Parity today is a *live* comparison: the same query through both front ends, byte for
byte. After the cut that comparison is gone — only committed goldens remain. A golden
does not tell you the tool drifted; it tells you the tool stopped matching a recording.
That is weaker, and it is acceptable only once Python has been shown to work where the
oracle cannot help: a machine with no Rust binary at all.

## What is already safe

- Pre-cut state is tagged `v0.9.1-split` with a frozen release in `releases/0.9.1/`
  (manifest + hashes; binaries gitignored).
- The pre-split monolith is archived at
  `/media/ray/data/archive/egr/2026-11-26-legacy/pre-split-src.tar.gz`, with a README.
- Every goldens fixture the post-cut world will rely on is committed and regenerable
  from its own script (`bench/tools/citation_fixtures.py`, `tools/capture_wire_frames.py`,
  `bench/coreb/quick_parity.py`).

## The rule that outranks the deadline

If step 3 does not pass, rc1 ships with the duplication and this document gets a dated
note saying why. A working product with legacy code beats a clean tree that cannot embed
a query.
