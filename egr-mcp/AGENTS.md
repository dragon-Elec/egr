# AGENTS.md — working on egr-mcp

The MCP wrapper for `egr`. Read `../egr/AGENTS.md` too: every constraint of the
binary applies here, since this package is a thin, honest shell around it.

## What this is

A [FastMCP](https://pypi.org/project/fastmcp/) server (stdio transport) exposing
exactly five tools — `quick`, `search`, `index`, `status`, `drop` — to any MCP
client. It shells out to an `egr` front end and shapes the JSON. It contains
**no search logic, no model, no storage**.

The front end is selectable: the Rust binary (the oracle) or the Python port
(`python -m pyegr.cli`). Both get the same argv and the same error envelope;
see `EGR_MCP_BACKEND` below.

`quick` is the no-index path and the first call for a foreign tree; `search` is
the incremental path over an index `index` built. Do not add a sixth tool
without deleting one: the surface is the product.

## Hard rules

- **No shell.** argv lists only, never `shell=True`. The query is untrusted
  input; string interpolation into a shell is a vulnerability.
- **Every subprocess call has a timeout.** On expiry the child is killed and a
  clear error names the command and the limit. `index` is **never** retried — a
  retry silently doubles an 8-minute job.
- **Only a nonzero exit is a failure.** stderr is diagnostic, not an error
  channel. On failure, prefer the structured `{"error":{message,hint}}` the
  binary prints on stdout (egr ≥ 0.4.0) and fall back to the stderr tail for
  older binaries.
- **The shim never computes.** No ranking, thresholding, merging legs,
  re-scoring, or "fixing" order. It may select keys, truncate for display, and
  annotate cost. All of that lives in `egr_mcp/shaping.py`, which is pure and
  binary-free.
- **No file I/O in Python.** Path resolution, CRLF semantics and byte offsets
  belong to the binary. The shim passes paths through.
- **Citations pass through intact:** `stale`, `indexed_mtime`, `line`,
  `line_end`, `quote`, `locator`, `legs`, `cosine`, `cosine_source`, `bm25`. An
  agent that cannot verify a hit cannot use it.
- **`rrf` stays absent** at the boundary, asserted by test. It is a regression
  guard against someone later forwarding the whole envelope.
- **Probe capabilities, do not trust the version string.** `egr --version`
  reports `0.7.0` across many milestones, so the version floor is coarse only;
  `check_capabilities()` runs `quick --help` (for `--judge`) and
  `status --fleet --json` (for a parseable fleet envelope) on the Rust backend,
  and one bounded behavioural probe per verb on the pyegr backend (argv
  presence is not implementation).
- **Backend selection is per call.** `EGR_MCP_BACKEND` (`pyegr` | `rust`), or
  `EGR_BIN` for the binary, else pyegr when `python -m pyegr.cli` imports. A
  verb the selected backend cannot run raises `EgrError` with a message naming
  the verb, the backend and the one that can serve it — never a
  traceback. The pyegr child runs `sys.executable -P -m pyegr.cli` with the
  checkout on `PYTHONPATH`; `-P` keeps the server's cwd from shadowing it.
- **Never invent destructive intent.** `drop` requires exactly one of `path` or
  `all=true`; both or neither is rejected **here**, independently of the binary.
  Two independent guards is the point.
- **Truncate what you return.** Bodies are capped (currently 2000 chars per
  result) with a `truncated` flag. One tool result must never be able to blow up
  the caller's context.
- **`k` is clamped 1..=100 in the wrapper**, not only in the binary.
- **No hidden state.** The only module-level state is the resolved startup config
  (binary path, default root). The client object is injected, which is what makes
  it testable without an MCP client library.

## Structure

```
egr_mcp/client.py    EgrClient — subprocess wrapper, MCP-free by design
egr_mcp/backend.py   front-end selection, argv prefix, per-verb probes
egr_mcp/shaping.py   raw JSON -> tool return value, pure, no binary needed
egr_mcp/server.py    FastMCP tools, thin wrappers over the client
tests/               pytest: shaping (no binary), live round trips (real binary)
```

`client.py` and `shaping.py` must stay importable and usable without FastMCP.
That separation is why the suite runs in ~80 s with no MCP plumbing.

## Build & test

```bash
cd egr-mcp
python -m venv .venv && .venv/bin/pip install -e . pytest
EGR_BIN=../target/release/egr .venv/bin/pytest -q
```

Requires **fastmcp == 4.2.4**, pinned exactly in `pyproject.toml`. The 2.x API
differs (no `get_tools()`, different `run()` signature) and 4.x minors have moved
the tool/schema API — check `fastmcp.__version__` before trusting any docs.

## Working agreements

- **The binary is the source of truth.** If a tool needs behaviour the CLI does
  not have, change the CLI (or report it) — never reimplement it here.
- **Report quirks, don't paper over them.** If `egr` returns something
  surprising, normalise it *and* document it in `README.md`, with the version it
  was observed on. But **never repair a malformed wire format**: a shim that
  heals a broken envelope also masks the next regression of the same shape,
  which is the worse failure. A `status --json` brace defect was fixed in the
  binary (`60932cb`) rather than compensated for here, and `tests/test_envelope.py`
  now asserts the envelope parses as printed — both idle and with a resident
  daemon — so a re-break fails at the boundary.
- **Docstrings are the tool schema.** FastMCP derives the schema from type hints
  and docstrings; a vague docstring is a vague tool. Keep them precise about
  cost (`show=true` is expensive) and defaults.
