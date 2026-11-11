# egr CLI contract

Everything an agent or script needs to know. One page; no guessing.

## Invocation

```
egr [GLOBAL OPTIONS] <COMMAND> [COMMAND OPTIONS]
```

| global flag | effect |
|---|---|
| `--root <PATH>` | index location. For `index` it defaults to the **target itself**; for everything else, the cwd. |
| `--json` | machine output on stdout. Errors become JSON too (below). |
| `--quiet` | suppress status chatter on stderr (`EGR_QUIET=1` does the same). |
| `--embedder stub\|gemma\|f2llm` | force a backend (default: auto). |
| `--threads <N>` | ONNX intra-op threads, 1..=32. |
| `--attention-units <N>` | `batch × max_len²` budget, >=10000. Lower = less RAM. |

## Commands

### `egr index <PATH> [--force] [--no-ignore] [--chunk-max-chars N] [--doc-title none|file|parent]`

Incremental by size+mtime+content-hash. Prunes vanished files. Live progress on
a tty (suppressed by `--json`/`--quiet`/non-tty).

- `.gitignore` / `.ignore` / `.rgignore` respected.
- **Naming a path explicitly always indexes it**, gitignored or not
  (`egr index .env` works).
- `--no-ignore` walks everything.
- `--force` wipes first; required after a model or chunking change.

JSON: `{"root","files_seen","files_updated","files_unchanged","chunks","seconds","model","pruned","cache_hits","cache_misses","cache_pruned"}`

`cache_misses` is the number of chunks embedded this run (0 on a warm re-index);
`cache_hits` were served from the by-embedded-text cache (SPEC §9.1).

### `egr search <QUERY> [--k N] [--path P] [--show] [--vector-weight W] [--lexical-weight W] [--query-task T]`

Hybrid BM25 + vector, fused with weighted RRF. `k` clamped 1..=100.

- Empty/whitespace query **errors** (exit 1) — it used to return arbitrary
  files ranked 1-2 with a confident score.
- `--path` resolves against `--root`; a vanished path yields `no results`.
- `--show` adds `body` per result (one round trip instead of two).
- `--vector-weight 0` = lexical only; `--lexical-weight 0` = semantic only.
  Use these to tell which leg answered a query.

JSON: `{"query","k","results":[{"rank","score","path","line","body"?}]}`

### `egr status`

No model load; ~2 ms. JSON: `{"root","indexed",…,"model","dim","chunks","paths","vectors"}`.
`vectors` is `consistent | inconsistent | missing`.

### `egr drop <PATH> | --all`

Neither or both → error (destructive intent must be unambiguous). Never embeds;
rewrites the vector file from the DB.

JSON: `{"dropped","paths"}` or `{"dropped","scope":"all"}`.

## Error contract (the part that matters for agents)

With `--json`, **every** failure — including bad argv and flag validation —
prints exactly one object on **stdout** and exits nonzero:

```json
{"error":{"message":"not indexed: /x — run `egr index <path>` first","hint":"run `egr index <path>` for that root first"}}
```

- exit `1` = command failure, exit `2` = argument/usage error.
- `message` is the full developer-facing reason (includes the anyhow cause chain).
- `hint` is the actionable next step, stable across commands.
- stderr still carries the human rendering; nothing is written to stdout on
  success other than the documented object.

Why: an agent that pipes stdout (`egr … --json 2>/dev/null`) previously got an
empty stream plus exit 1 and could only guess. Silent failure is worse than a
loud one.

## Measured behaviour (f2llm-80m-q8, i5-12400F, 6 threads)

| operation | time |
|---|---|
| `status` | 2 ms |
| `search` (cold process) | ~530 ms, of which 3 ms is the query |
| `search` (further queries, same process) | ~3 ms |
| `index` 42 files / 50 chunks | ~4.4 s |
| 4 MB repo (projected, measured rate) | ~8 min |

The 530 ms is model load (274 ms session + 220 ms tokenizer) — unavoidable per
process. Not an index problem.

## Recipes

```bash
# is the semantic leg carrying it?
egr search "pod restart policy" --lexical-weight 0 --json

# is BM25 carrying it?
egr search "funcName" --vector-weight 0 --json

# agent loop, one round trip per hit
egr search "where are tokens refreshed" --json --show | jq '.results[] | {path, line, body}'

# index a repo, respecting its ignores
egr index ~/proj --json

# force a specific backend for an A/B
egr --embedder gemma search "q" --json | jq -r '.results[].path'
```
