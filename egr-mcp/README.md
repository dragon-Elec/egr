# egr-mcp

A [FastMCP](https://pypi.org/project/fastmcp/) (stdio) server that wraps the
**`egr`** hybrid BM25 + embedding semantic-search CLI over local files. It
exposes exactly four tools — `search`, `index`, `status`, `drop` — to any MCP
client (Claude Desktop, Claude Code, opencode, …) with zero Python knowledge
required of the model.

The Rust binary itself is *not* modified or bundled; this package shells out
to it with `--quiet --json` and shapes the output for agent consumption.

## Install

Requires Python >= 3.11.

```bash
git clone <this repo> && cd egr-mcp
python -m venv .venv
.venv/bin/pip install -e .
```

The console script `egr-mcp` is installed; it starts the MCP server over
stdio.

### Binary resolution

The server locates the `egr` binary in this order:

1. `$EGR_BIN` (absolute path to the executable)
2. `shutil.which("egr")` — i.e. an `egr` on `PATH`
3. Built-in fallback: `/media/ray/data/maintainance/basic-RE/egr/target/release/egr`

If none exists, the server logs a warning naming `EGR_BIN` at startup and
every tool call returns a clear error.

### Version floor (skew handling)

`egr_mcp/client.py` declares `MIN_EGR_VERSION = "0.5.0"`. The wrapper probes
`egr --version` **once** per resolved binary and freezes the verdict:

- **Below the floor:** a one-line `ERROR` on stderr names both versions and
  the fix at startup (a startup message never reaches an agent's
  transcript), and **every tool call** then fails with a per-call error
  naming the floor — that per-call error is what actually informs the agent.
  The server does **not** hard-exit.
- **At or above the floor:** search responses are shaped by **explicit key
  selection** (known keys taken, unknown keys dropped), so additive binary
  changes never leak surprise fields into an agent's context.

The rule this falls out of: **a rename or removal in the binary bumps the
floor; an addition does not.** Additions are absorbed silently; anything a
release depends on by name must exist.

## Register with an MCP client (stdio)

```jsonc
// e.g. claude_desktop_config.json, or an opencode/Claude Code MCP block
{
  "mcpServers": {
    "egr": {
      "command": "/media/ray/data/maintainance/basic-RE/egr-mcp/.venv/bin/egr-mcp",
      "env": {
        "EGR_BIN": "/media/ray/data/maintainance/basic-RE/egr/target/release/egr"
      }
    }
  }
}
```

The server's **default root** is its startup working directory (resolved once
at startup, logged to stderr, and reported by the `status` tool). Point the
MCP client at your project directory to make that the default, or pass `root`
per call.

## Tool reference

### `search(query, root=None, path=None, k=10, detail="snippet", per_file=3)`

Hybrid (BM25 + vector, fused) semantic search over an indexed root.
`k` is clamped client-side to 1..=100.

`detail` — the ladder (measured at k=10):

| detail | cost | what a hit carries | use it for |
|---|---|---|---|
| `"paths"` | ~1 KB | rank, path, `line..line_end`, `legs`, `cosine`, `bm25` — no `match`, no `body` | mapping a topic across files cheaply |
| `"snippet"` (default) | ~2 KB | everything above plus `match` (`line`, `text`, `synthetic`) | the one call to judge a hit before reading more |
| `"full"` | ~19 KB | everything above plus `body` (capped at 2000 chars) with a `truncated` flag | only when a hit is already judged worth reading in full |

`per_file` (default 3, `0` disables) caps hits per file; capped rows are
backfilled at the tail in rank order, so recall never drops — only ordering
changes. Top-level `files` counts distinct paths in the output;
`suppressed_same_file` counts what the cap removed before backfill.

Reading a hit:

- `line..line_end` is the **chunk's** span in the file (a chunk is up to
  ~2000 chars / ~120 lines; `line` alone is the chunk START and can sit
  ~119 lines from the text that matched).
- `match.line` is the line the **snippet** itself is centred on — use it as
  the locator.
- `match.synthetic: true` means the match text is a generated preview from a
  **vector-only hit — not a literal term occurrence** in the file. Do not
  treat `match.line` as a locator when it is true.
- `cosine` is bounded 0..1 and comparable across hits — the one number worth
  judging on when non-null. `bm25` is corpus-relative and not comparable
  across queries. `legs` shows which retrieval leg (vector / lexical) found
  the hit and at what rank within that leg (`null` = that leg missed it).
- **There is deliberately no fused confidence score; judge a hit on `legs`
  plus `cosine`/`bm25`.** See "Why `rrf` was removed" below.

Top-level keys: `query`, `k`, `files`, `suppressed_same_file`, `results`
(and a `note` instead of results for the `no results` quirk). The wrapper
shapes results by explicit key selection; fields the binary adds later do
not leak through.

### `index(path, root=None, force=False, no_ignore=False)`

Index a file or folder (incremental by size+mtime+content-hash; prunes
vanished files). **Cost: ~8 minutes per 4 MB of source** — budget
accordingly. The timeout defaults to 1800 s, configurable via the
`EGR_MCP_INDEX_TIMEOUT` env var (seconds). `index` is **never retried** by
the wrapper — a timed-out run is killed and leaves **partial state**; the
same command resumes incrementally, so re-run it to complete.

Since `egr` 0.2.0, omitting `root` writes the index under `<path>/egr/`;
pass `root` only when you want it elsewhere. `force=true` rebuilds from
scratch (required after a model swap); `no_ignore=true` bypasses
`.gitignore`/`.ignore`. Returns the summary dict: `files_seen`,
`files_updated`, `files_unchanged`, `chunks`, `seconds`, `model`, `pruned`.

### `status(root=None)`

Index status: `indexed`, `model`, `dim`, `chunks`, `paths`, `vectors`
consistency, plus `binary_version` (from `egr --version`) and the `root`.
**Cheap: no model load, ~2 ms** — use it to check whether a root is indexed
at all before running `search` or `index`.

### `drop(path=None, all=False, root=None)`

Remove one indexed path (`{"dropped", "paths"}`) or the entire index
(`all=true` → `{"dropped", "scope": "all"}`). Destructive: `all=true` must be
explicit; passing neither or both is rejected **in the wrapper**, independently
of the binary — two independent guards is the point. `dropped` counts chunks
removed, not files.

## Why `rrf` was removed (and `score` with it)

`egr` 0.5.0 emits an `rrf` field per hit (weighted-reciprocal-rank fusion
bookkeeping). The wrapper **removes it entirely** — it is not renamed, and
there is **no migration path to any `score` field**, because a migration
preserves the trap.

The arithmetic that justifies the removal (measured, egr 0.5.0):

- a **rank-1 vector-only** hit scores `rrf = 0.016393`
- a **worse rank-8 both-legs** hit scores `rrf = 0.030303`

The fused number alone ranks the worse hit higher. Its magnitude is
meaningless, an LLM will invent a threshold for it, and the only real
information it carries — the ordering — is already carried by `rank` and
the array order. Judgement belongs on `legs` + `cosine`/`bm25`, which the
wrapper keeps.

## Deliberately non-exposed binary flags

| flag | why not exposed |
|---|---|
| `--vector-weight`, `--lexical-weight` | fusion weights are tuning knobs, and the results now **self-diagnose**: `legs` shows which leg found a hit, `cosine`/`bm25` show how strongly. An agent tweaking fusion weights is superstition with a round-trip cost. |
| `--query-task`, `--embedder` | deployment/model concerns belonging to the operator's config, not per-call agent knobs. |
| `--threads`, `--attention-units` | resource tuning for the operator's machine, not the agent's. |
| `--chunk-max-chars`, `--doc-title`, `--chunk-overlap-lines` | **chunking flags are dangerous here**: an agent re-indexing with different chunking would build indexes a later search cannot read coherently. Chunking is a whole-corpus decision, made once by the operator. |

The boundary rule all of the above falls out of: **the wrapper may select
keys, truncate, and annotate cost; it may not compute, rank, threshold, or
invent flags the binary lacks.**

## Behavioural guarantees

* **No shell.** `egr` is invoked via argv lists (`shell=False`), never
  `shell=True`.
* **Timeouts everywhere, no retries.** On timeout the child is killed and a
  clear error naming the command and elapsed limit is returned; for `index`
  the error says the state may be partial and that the same command resumes
  incrementally. `index` is never retried automatically (a retry would
  double the work).
* **stderr is diagnostic.** Only a nonzero exit is a failure; on failure the
  structured `{"error":{message,hint}}` envelope (egr >= 0.4.0) is preferred
  and the last ~2000 chars of stderr ride along as supporting detail.
  Human telemetry (`--quiet`/`EGR_QUIET=1`) is suppressed anyway.
* **JSON failures are loud.** If `egr` exits 0 but prints non-JSON, the
  error includes the first 500 chars of stdout and the stderr tail.
* **No hidden state.** The module's sanctioned state is the frozen startup
  config (resolved binary, default root) plus the one-per-binary version
  probe verdict; the client object is injected into the tools.
* **Truncate what you return.** `body` is capped at 2000 chars per hit with
  a `truncated` flag; one tool result must never be able to blow up the
  caller's context.

## Known `egr` quirks handled here

These are `egr` behaviours that differ from what a naive JSON wrapper would
expect; `egr-mcp` normalises them and reports rather than hides them:

1. A `search` whose `--path` filter matches nothing accessible prints the
   literal text `no results` (not JSON) with exit 0 (verified on 0.2.0 and
   still present in 0.5.0). The server normalises it to an empty result
   list with an explanatory `note`.
2. ~~A failed `search` against a root with no index creates an empty
   `<root>/egr/` directory~~ — **fixed in `egr` 0.2.1** (`3f3aed8`):
   `search` now checks for `index.db` before opening the store, so a
   mistyped or unindexed root fails in ~2 ms and leaves no filesystem
   state behind. `status` on a fresh root correctly reports
   `{"indexed": false}`.
3. `egr search` with an empty query errors (exit 1) with a structured
   `{"error":{"message","hint"}}`; the server propagates both verbatim.
4. `--detail full` emits `match` **or** `body` per hit (contract:
   `match?|body?`); `--show` is a deprecated alias for `--detail full` that
   warns on stderr (verified on 0.5.0). The wrapper always passes
   `--detail` explicitly and never `--show`.

## Development

```bash
.venv/bin/pip install -e . pytest
.venv/bin/pytest -q          # client tests run the real binary over temp dirs
.venv/bin/python -m egr_mcp.server   # run the server directly
```

`egr_mcp/client.py` is deliberately MCP-free: you can drive `EgrClient` from
a REPL or pytest without any MCP client library.
