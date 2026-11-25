# Migration: Python owns egr, Rust owns inference

Ray, 2026-11-25: "move everything to Python, keep only what really has to be in
Rust."

This is the plan. It is ordered so every step is verifiable against the current
binary, which stays as the oracle until the port is done.

---

## What stays Rust, and nothing else

| piece | stays Rust | why |
|---|---|---|
| model load and forward pass (ort, burn, cubecl) | **yes** | the only code that needs these crates |
| the daemon that holds them and serves over a socket | **yes** | same |
| a vector-scan kernel, *if measured necessary* | maybe, PyO3 | the only hot path Python cannot reach parity on (see risk 1) |

Everything else moves: CLI, argument parsing, tree walk, chunker, ceremony,
SQLite store, FTS5, vector file, RRF fusion, `search`, `quick` orchestration,
`index`, `status`, `drop`, `verify`, `--dry-run`, the MCP wrapper.

Expected Rust surface afterwards: about 2-3k lines (`src/infer/`, `src/models/`,
`src/daemon/`, `src/proto/`). Expected Python: 5-7k lines.

## Order, each step gated on identical output

The oracle is the current `egr` binary at HEAD. Every layer is ported, then both
run on the same input and the outputs are compared byte for byte. A layer is done
when the comparison is exact, or when a difference is explained and accepted on
purpose.

1. **Chunker.** `python -m egr.chunker` over `probe/corpus` and `src/`, emitting
   `(path, start_line, end_line, text)`. Gate: byte-identical chunk text and
   boundaries. This is the highest-risk port because every measurement in the
   repo depends on it.
2. **Ceremony.** Query and document text, plus the digest. Gate: identical
   strings for both `--doc-title` settings, and a digest that changes exactly
   when the Rust one does.
3. **Store.** SQLite schema, FTS5 index, `vectors.bin` (EGR2). Gate: a store
   written by Python opens in Rust and vice versa, and a search over it returns
   the same rows.
4. **Search.** Vector scan, BM25 leg, RRF fusion, per-file cap. Gate: identical
   hit lists on the probe and CoREB.
5. **`quick` orchestration.** Walk, static call to the daemon, union, slices,
   judge call, render. Gate: 45/48 found and 36/48 top-1 on the probe, 112/120 on
   CoREB, same hits in the same order.

   **Landed 2026-11-25: the pure core only** — `pyegr/route.py` (the shape
   predicate, `plan_with` with the deep threshold at `2 *` the cap the deep
   route selects, the lexical three-way state) and `pyegr/quick.py`
   (`slice_words`, `assemble` over already-scored legs, the strict per-file cap,
   the `--json` envelope). Its gates are shaped, not ranked: the probe replays
   13 identifier / 37 NL and CoREB's picked 120 replays 0 / 120, and the
   envelope's key order matches the 0.9.1 binary.

   **Landed 2026-11-26: the driver, end to end.** `pyegr/quick_run.py` plus
   `_cmd_quick`: census, walk+chunk, potion scores over the daemon (paged at 64
   rows), the transient FTS5 leg, `slice_words`, one batched judge call (`Score`
   for hs1, embedder cosine as the rollback), then `assemble`/`to_json`. No
   in-process model: a missing daemon or a missing potion resident is a typed
   failure, not a fallback load.

   Measured against the 0.9.1 binary on `probe/corpus` (`k=40`, 50 queries,
   hs1 on the daemon's default seat; harness and artifact in
   `bench/quick-wire/`): **50/50 per-query rank equality and identical top-10
   lists**, both sides **36/49 top-1, 41/49 top-3, 46/49 found@10**.
   `--judge embedder` reproduces the oracle's order and cosines exactly; the
   budget, max-bytes, empty-query and missing-path failures are byte-identical,
   and paths/snippet/full envelopes match key-for-key.

   **The gate's `45/48` is a replica number, not the binary's.** Its frozen pool
   (`bench/window-locator-hs1/pools.json`) came from a Python potion replica
   whose static top-25 for idx 18 omits `lib/retry.rs`; the binary and the port
   both rank it 3rd, so the scored denominator is 49 on this corpus (idx 19 is
   the one candidate miss). The oracle gives 46/49 too, so the one-query delta
   is the replica, not this lane. CoREB was not run: the probe decides this
   gate.

   **Landed 2026-11-26: `--locator`.** `pyegr/locator.py` (the protobuf table
   reader plus per-token MaxSim over 32-token/16-stride windows) and the
   `pick` / `maxsim-rrf` wiring in `quick_run.py`. Gate: CoREB 120 at
   `--infer-runtime ort` — `off` and `pick` are **120/120 per-query identical**
   to the binary (112/64 and 111/60 found@10/top-1). `maxsim-rrf` is wired and
   runnable but was not re-measured; it still costs 2x pairs on this corpus,
   not the 1.36x probe fraction. Evidence:
   `bench/coreb/REPORT-LOCATOR-PARITY.md`.
6. **CLI surface.** Every verb, flag, exit code and JSON envelope, including the
   error contract. Gate: the CLI contract tests in `src/commands/*_tests.rs` are
   ported to pytest and pass.

Each step lands as one commit, in this order, with the Rust code it replaces
deleted in the same commit or the next one.

## Risks, named

**Warm `search` latency.** Rust does the int8 scan at 4-6 ms. numpy on the same
data is slower: int8 dot products do not vectorise as well, and mmap plus numpy
adds overhead. This is the one place where a thin PyO3 kernel may be justified.
Measure before deciding; do not assume.

**Start-up.** A Python process costs 25-40 ms before it does anything. `quick`
runs at 300-600 ms, so this is noise there. `search` at 6 ms becomes 30-45 ms,
which is a visible regression. That is risk 1 again, with a different cause.

**Two chunkers.** Forbidden. The moment Python chunks and Rust also chunks, the
numbers stop meaning anything. Port the chunker first and delete the Rust one, or
have the daemon chunk for both paths.

**Losing the oracle.** The Rust binary must keep building until the port is
verified. Do not delete `src/` wholesale before the equivalence gates pass.

## What this buys

The 302 s edit loop becomes zero for everything except the daemon. That daemon
changes when models, runtimes or kernels change, which is rare. The 5-minute wall
would stop being part of daily work.
