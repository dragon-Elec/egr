# AGENTS.md — working on egr-mcp

The MCP wrapper for `egr`. Read `../egr/AGENTS.md` too: every constraint of the
binary applies here, since this package is a thin, honest shell around it.

## What this is

A [FastMCP](https://pypi.org/project/fastmcp/) server (stdio transport) exposing
exactly four tools — `search`, `index`, `status`, `drop` — to any MCP client. It
shells out to the `egr` binary and shapes the JSON. It contains **no search
logic, no model, no storage**.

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
egr_mcp/client.py   EgrClient — subprocess wrapper, MCP-free by design
egr_mcp/server.py   FastMCP tools, thin wrappers over the client
tests/              pytest, driving the REAL binary over temp roots
```

`client.py` must stay importable and usable without FastMCP. That separation is
why the 29 tests run in ~11 s with no MCP plumbing.

## Build & test

```bash
cd /media/ray/data/maintainance/basic-RE/egr-mcp
python -m venv .venv && .venv/bin/pip install -e . pytest
.venv/bin/pytest -q
```

Requires **fastmcp >= 4.1, < 5**. The 2.x API differs (no `get_tools()`, different
`run()` signature) — check `fastmcp.__version__` before trusting any docs.

## Working agreements

- **The binary is the source of truth.** If a tool needs behaviour the CLI does
  not have, change the CLI (or report it) — never reimplement it here.
- **Report quirks, don't paper over them.** If `egr` returns something
  surprising, normalise it *and* document it in `README.md`, with the version it
  was observed on. `client.py` has a `no results` special-case for exactly this
  reason, and it should be deleted the moment the binary stops emitting it.
- **Docstrings are the tool schema.** FastMCP derives the schema from type hints
  and docstrings; a vague docstring is a vague tool. Keep them precise about
  cost (`show=true` is expensive) and defaults.
