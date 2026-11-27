# egr-mcp

A [FastMCP](https://pypi.org/project/fastmcp/) (stdio) server that wraps the
**`egr`** hybrid BM25 + embedding semantic-search CLI over local files. It
exposes five tools to any MCP client (Claude Desktop, Claude Code, opencode, …)
with zero Python knowledge required of the model.

The Rust binary itself is *not* modified or bundled; this package shells out
to it with `--quiet --json` and shapes the output for agent consumption.

## Install

Requires Python >= 3.11 and a built `egr` binary.

```bash
cd egr-mcp
python -m venv .venv
.venv/bin/pip install -e .
```

The console script `egr-mcp` is installed; it starts the MCP server over
stdio. `fastmcp` is **pinned** to an exact version: its tool/schema API moved
between 4.x minors and this package depends on that API.

### Binary resolution

The server locates the `egr` binary in this order:

1. `$EGR_BIN` (absolute path to the executable)
2. `shutil.which("egr")` — i.e. an `egr` on `PATH`
3. The checkout's own build: `<repo>/target/release/egr`, derived from this
   file's location — so a fresh clone works with no configuration

If none exists, every tool call returns a clear error naming `EGR_BIN`.

### Backend selection

The wrapper drives one of two front ends, chosen per call (`egr_mcp/backend.py`):

1. `EGR_MCP_BACKEND=pyegr|rust` — an explicit pin.
2. `$EGR_BIN` set → `rust` (that variable only ever named the executable).
3. Otherwise `pyegr` when `python -m pyegr.cli` imports from this checkout, else
   `rust`.

Since 2026-11-27 `./egr` IS the Python front end and the Rust binary lives beside
it as `./oracle-egr` (parity only, deleted at rc1). So rule 3 already selects the
product, and `EGR_MCP_BACKEND=pyegr` does not need to be set: an explicit pin only
matters when rule 2 fires (`EGR_BIN` is exported in the environment) and you want
the port anyway. If you DO pin `EGR_MCP_BACKEND=rust`, point `EGR_BIN` at
`./oracle-egr` — `egr` on PATH may now be a Python console script.

The pyegr child is `sys.executable -P -m pyegr.cli`, given the same argv the
binary would get, with the checkout on `PYTHONPATH`. `-P` matters: `python -m`
otherwise puts the server's cwd first on `sys.path`, so a project that happens
to contain a `pyegr/` directory would shadow the port.

A verb one backend cannot serve fails with `EgrError`, whose
message names the verb, the backend and the one that can serve it (with the
`EGR_MCP_BACKEND=...` to set). The probe that decides this is behavioural, not
`--help`-based: `quick`, `search`, `index`, `drop`, `status` and `verify` each
run one bounded sentinel and an `UnsupportedError` from the port counts as
"cannot serve". When a migration lane lands, the probe flips on its own.

## The five tools

| tool | needs an index? | use it for |
|---|---|---|
| **`quick`** | **no** | first contact with any tree; one shot, nothing written |
| `search` | yes | repeat queries against an indexed tree |
| `status` | no | is this root indexed? `fleet=True` for daemons |
| `drop` | yes | remove a path or wipe the index |

`quick` is the one to reach for first: it walks, chunks, ranks and returns
without creating an index, a daemon, or any file. `search` is the cheaper
repeat path once a tree is indexed.

`index` is not exposed as a tool on purpose: a build pins every core for
minutes and reads as a hang. Run it from the CLI, `egr index <path>`, as an
operator action.

## Tool reference

### `quick(query, path, k=10, detail="snippet", judge=None, per_file=1)`

Index-free semantic search over a file or folder. **No index, no persistent
state, nothing written to disk** — verified by test (`quick` leaves the
directory listing unchanged).

- `judge`: `"hs1"` (cross-encoder, the binary's default and better ranking) or
  `"embedder"` (cosine rollback). Omit to use the default.
- `per_file` (**default 1, `0` means unlimited**): the strict per-path cap. At
  most N chunks per distinct file; later chunks of a repeated path are
  **dropped**, not backfilled, so the top-k stays k distinct answers. `search`
  differs on purpose (default 3, backfilled) — see `CLI.md`. `files` counts
  distinct paths returned and `suppressed_same_file` counts what the cap
  dropped. Raise it to read several chunks of one file.
- **`cosine` is not bounded 0..1 here.** `cosine_source` says what produced
  it: `"rerank"` is the hs1 cross-encoder's logit (unbounded, often negative,
  comparable only within one query's hits); `"rerank_cosine"` is
  `--judge embedder`'s cosine (0..1). Always read the pair together.
- Hits carry **no** `stale`/`indexed_mtime`: the bytes were read during this
  call, so they are current by construction.
- `mode`, `judge`, `est_seconds` are echoed so the ranking is attributable;
  `skipped` counts files the walk could not read, so coverage gaps are visible;
  `timings` is the cost (below).

### `search(query, root=None, path=None, k=10, detail="snippet", per_file=3)`

Hybrid (BM25 + vector, fused) search over an indexed root. `k` is clamped
client-side to 1..=100. `per_file` (default 3, `0` disables) caps hits per
file; capped rows are backfilled at the tail in rank order, so recall never
drops — only ordering changes.

### `timings` — the run's cost, verbatim

Both search tools return the binary's own `timings_ms` as `timings`: per-stage
milliseconds (`walk`, `static`, `embed`, `rerank`/`judge`, `daemon`, `total`, …),
passed through untouched. The wrapper never sums, rounds or recomputes it.

Use it to attribute a slow call before blaming the tool: measured on this box,
a cold `quick` spent **8,704 of 8,788 ms in `judge`** (`judge_load: 0`,
`via_daemon: true`) — the cost was the scorer's first forward, not the walk or
the tree. `est_seconds` is the binary's projection **before** the run; the two
disagreeing is exactly what a cold model looks like. `None` means the binary
printed no timing (an older build), never zero.

### `detail` — the ladder (measured at k=10)

| detail | cost | what a hit carries | use it for |
|---|---|---|---|
| `"paths"` | ~1 KB | rank, path, `line..line_end`, `legs`, `cosine`, `bm25` | mapping a topic across files cheaply |
| `"snippet"` (default) | ~2 KB | above plus `match` | the one call to judge a hit before reading more |
| `"full"` | ~19 KB | above plus `body` (capped at 2000 chars) + `truncated` | only when a hit is already judged worth reading |

### Reading a hit

- `line..line_end` is the **chunk's** span in the file (a chunk is up to
  ~2000 chars / ~120 lines; `line` alone is the chunk START and can sit far
  from the text that matched).
- `match.line` is the line the **snippet** is centred on — use it as the
  locator.
- `match.quote` is the **complete source line**, copied verbatim (capped at
  200 chars; `match.quote_truncated` says when). This is the field to quote
  back at a user without reading the file — `match.text` is a *rendering*
  (re-centred window, newlines flattened, ellipses added), not the file's
  characters. `quote` is `null` when no honest line exists.
- `match.locator` is how strong that line's claim is: `"term"` (the lexical
  leg found this chunk — the token is part of why it ranked), `"occurrence"`
  (a token really occurs there but did **not** drive the ranking — a hint, not
  an answer), `"preview"` (no token occurs; `match.line` is just the chunk
  start). Require `"term"` if a line must be the answer. `match.synthetic` is
  derived from this by the binary, so they always agree.
- `legs` shows which retrieval leg (vector / lexical) found the hit and at what
  rank within that leg (`null` = that leg missed it). `cosine` on the `search`
  path is bounded 0..1; `bm25` is corpus-relative and comparable only within
  one query.
- **There is deliberately no fused confidence score; judge a hit on `legs`
  plus `cosine`/`bm25`.** See "Why `rrf` was removed" below.

### `status(root=None, fleet=False)`

- `fleet=False`: index state for `root` — `indexed`, `model`, `dim`,
  `chunks`, `paths`, `vectors` consistency, `binary_version`. Cheap: no model
  load, ~2 ms.
- `fleet=True`: every daemon in the default socket dirs, each with `pid`,
  `uptime_s`, `rss_mb`, `requests_served`, `socket` and the `residents` table
  (`model`, `kind`, `model_id`, `runtime`, `idle_s`). Use it to see whether a
  daemon is warm before blaming latency. `count` is how many answered;
  `not_answering` counts socket nodes that exist but did not reply — a wedged
  daemon is shown, not hidden. An empty fleet is a normal answer.

### `index(path, root=None, force=False, no_ignore=False)`

Incremental by size+mtime+content-hash; safe to re-run, resumes where it
stopped. **Cost: ~8 minutes per 4 MB of source.** Timeout defaults to 1800 s
(`EGR_MCP_INDEX_TIMEOUT` overrides). `index` is **never retried** — a timed-out
run is killed and leaves partial state; the same command resumes, so re-run it.
Omitting `root` writes the index under `<path>/egr/`. `force=True` rebuilds
from scratch (required after a model swap).

### `drop(path=None, all=False, root=None)`

Remove one indexed path (`{"dropped", "paths"}`) or the entire index
(`all=true` → `{"dropped", "scope": "all"}`). Destructive: `all=true` must be
explicit; passing neither or both is rejected **in the wrapper**,
independently of the binary — two independent guards is the point. `dropped`
counts chunks removed, not files.

## Version floor vs. capability probe

`MIN_EGR_VERSION = "0.5.0"` is a **coarse** gate, and deliberately not the real
one. `egr --version` reports `0.7.0` across many milestones, so a genuinely old
installed 0.7.0 passes a 0.7.0 floor while lacking `quick` and `--judge`. A
version comparison cannot answer "does this binary have the flag".

So the wrapper **probes capabilities** once per front end, and raises an
`EgrCapabilityError` naming the remedy when a probe fails. On the Rust backend:

1. `egr quick --help` must mention `--judge` — one probe, two facts: the verb
   exists *and* it accepts the flag this wrapper forwards. A binary with
   `quick` but no `--judge` would accept the tool call and silently rank with a
   different stage-2 than the docstring promises.
2. `egr status --fleet --json` must parse as an object with a `fleet` array —
   a control op on the daemon's listener thread, so no model load and no queue
   wait. Parsing (rather than grepping help) also catches a malformed fleet
   envelope, which is what the agent's daemon view depends on.

On the pyegr backend each of `quick`, `search`, `index`, `drop`, `status` and
`verify` gets one bounded behavioural probe (a sentinel that fails in the
verb's own validation, so it never walks or loads a model). A verb whose probe
comes back as the port's `UnsupportedError` is reported unavailable, with the
Rust binary named as the backend that serves it.

All probes are cheap control ops: no model load, no index read, safe to run
once per front end.

The rule this falls out of: **a rename or removal in the binary bumps the
floor; an addition does not.** Anything a release depends on by name is probed.

## Why `rrf` was removed (and `score` with it)

`egr` emits an `rrf` field per hit (weighted-reciprocal-rank fusion
bookkeeping). The wrapper **removes it entirely** — it is not renamed, and
there is **no migration path to any `score` field**, because a migration
preserves the trap.

The arithmetic that justifies the removal (measured, egr 0.5.0):

- a **rank-1 vector-only** hit scores `rrf = 0.016393`
- a **worse rank-8 both-legs** hit scores `rrf = 0.030303`

The fused number alone ranks the worse hit higher. Its magnitude is
meaningless, an LLM will invent a threshold for it, and the only real
information it carries — the ordering — is already carried by `rank` and the
array order. `tests/test_envelope.py` asserts its absence, so a later
"helpfully forward the envelope" change fails loudly.

## Deliberately non-exposed flags

| flag | why not exposed |
|---|---|
| `--vector-weight`, `--lexical-weight` | fusion weights are tuning knobs, and results self-diagnose: `legs` shows which leg found a hit, `cosine`/`bm25` how strongly. An agent tweaking weights is superstition with a round-trip cost. |
| `--query-task`, `--embedder`, `--infer-runtime` | deployment/model concerns belonging to the operator's config, not per-call agent knobs. |
| `--threads`, `--attention-units`, `--max-tokens`, `--allow-truncation` | resource tuning for the operator's machine. `--allow-truncation` is a lossy escape hatch that must not be one tool-call away. |
| `--chunk-max-chars`, `--doc-title`, `--chunk-overlap-lines` | **chunking flags are dangerous here**: re-indexing with different chunking builds indexes a later search cannot read coherently. Chunking is a whole-corpus decision, made once by the operator. |
| `--static-depth`, `--union-cap`, `--bm25-quota`, `--budget`, `--max-bytes` | candidate-selection and resource guards already defaulted correctly by the binary; exposing them invites an agent to "tune" a stage it cannot measure. |
| `--locator`, `--rerank-slice-words` | measured dead ends (see the main repo's `bench/window-locator-hs1/`); default OFF ships for a reason. |
| `--fast` | trades quality for speed with no way for an agent to know whether that trade was acceptable. |
| `serve` | daemon lifecycle belongs to the operator; agents get `status(fleet=True)` to *observe* it, never to start or stop one. |

The boundary rule all of the above falls out of: **the wrapper may select
keys, truncate, and annotate cost; it may not compute, rank, threshold, or
invent flags the binary lacks.**

## Behavioural guarantees

* **No shell.** `egr` is invoked via argv lists (`shell=False`).
* **Timeouts everywhere, no retries.** On timeout the child is killed and a
  clear error names the command and limit; for `index` it says the state may be
  partial and that the same command resumes. `index` is never retried (a retry
  would double the work).
* **stderr is diagnostic.** Only a nonzero exit is a failure; the structured
  `{"error":{message,hint}}` envelope is preferred over the stderr tail, and
  the `hint` is carried into the raised error intact.
* **JSON failures are loud.** If `egr` exits 0 but prints non-JSON, the error
  includes the first 500 chars of stdout and the stderr tail.
* **Truncate what you return.** `body` is capped at 2000 chars per hit with a
  `truncated` flag; one tool result must never blow up the caller's context.
* **No file I/O in Python.** Path resolution, CRLF semantics and byte offsets
  belong to the binary; the shim passes paths through.

## Known `egr` quirks and defects

1. **`status --json` emitted one surplus `}` with a resident daemon** (Nov 22
   build, up to `60932cb`). It was invalid JSON exactly when the daemon answer
   mattered, because `status_json` closed the daemon object and then appended
   `socket` with another brace. **Fixed in the binary**; the wrapper has no
   repair path and must not grow one — a shim that heals a malformed envelope
   would also mask a future regression of the same shape. `tests/test_envelope.py`
   asserts the envelope parses as printed, both idle and with a resident daemon,
   so a re-break fails at the boundary.
2. **`quick`'s `cosine` is a rerank logit, not a cosine** — unbounded, often
   negative. `cosine_source` is the only thing that distinguishes it:
   `"rerank"` (hs1 cross-encoder logit) vs `"rerank_cosine"` (`--judge
   embedder`, genuinely 0..1). The wrapper passes `cosine_source` through
   unconditionally and documents the pair, because without it a negative
   "cosine" reads as a broken number. Open on the Rust side: rename the field.
3. A `search` whose `--path` filter matches nothing printed the literal text
   `no results` (not JSON) with exit 0 up to egr 0.5.x. Current builds emit
   real JSON with an empty `results` array; the normalisation remains only as
   compatibility for an old binary.
4. `egr search` with an empty query errors (exit 1) with a structured
   `{"error":{"message","hint"}}`; the wrapper propagates both verbatim.
5. `--detail full` emits `match` **or** `body` per hit (contract:
   `match?|body?`); `--show` is a deprecated alias for `--detail full`. The
   wrapper always passes `--detail` explicitly and never `--show`.

## Development

```bash
cd egr-mcp
python3 -m venv --system-site-packages /tmp/opencode/mcp-venv
/tmp/opencode/mcp-venv/bin/pip install -e '.[test]'
EGR_BIN=/path/to/egr EGR_REPO_ROOT=/path/to/repo \
  /tmp/opencode/mcp-venv/bin/pytest -q
/tmp/opencode/mcp-venv/bin/python -m egr_mcp.server   # run the server directly
```

**Run it from a venv, not the system interpreter.** The system python has no
`fastmcp`, so a bare `python3 -m pytest` fails at collection (measured
2026-11-26: `ModuleNotFoundError`, zero coverage); `--system-site-packages`
keeps the distro numpy/pydantic instead of rebuilding them.

`EGR_BIN` names the binary explicitly — do not rely on `PATH`, which has no
`egr` here. `EGR_REPO_ROOT` must point at a checkout containing `models/`: the
binary resolves its model artifacts from the repo root it was built in, so a
binary built elsewhere cannot find potion or hs1 and `quick` fails with
`potion artifact missing`.

`tests/conftest.py` skips the fastmcp-dependent tests with the install command
when the package is absent (a skip that names its reason, not an import error at
collection), and puts every daemon the suite spawns on a private socket
(`EGR_SOCKET`, `EGR_TEST_FLEET_DIRS`) so a run never touches the default socket
and cleans up after itself.

`pyproject.toml` carries `addopts = "-p no:tach"`: a system-wide `tach`
package ships a pytest plugin that declares a hook argument pytest 8 removed, so
under the `pytest>=8` test extra it aborted the whole session during plugin
registration. Blocking it by name is a no-op where tach is not installed.

The suite is **103 tests** (101 passed / 2 skipped where the pyegr port is not
present) and needs the binary and its model weights — no MCP client, no network.
`egr_mcp/client.py` and `egr_mcp/shaping.py` are deliberately MCP-free: you can
drive `EgrClient` from a REPL or pytest without any MCP machinery, and the
shaping functions need no binary at all.
