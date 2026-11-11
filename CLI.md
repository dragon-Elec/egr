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

JSON: `{"root","files_seen","files_updated","files_unchanged","chunks","seconds","model","pruned","cache_hits","cache_misses","cache_pruned","skipped":{"binary","too_big","non_utf8","failed"}}`

`skipped` names every skip by category (SPEC §2.5: every skip is counted and
named — these numbers used to reach stderr only, so a machine caller could not
tell `12 files skipped as binary` from a clean index). All four keys are always
present; a zero is literal. `too_big` is the >32MB class. Human mode still
prints the same per-category `warning:` lines on stderr.

`cache_misses` is the number of chunks embedded this run (0 on a warm re-index);
`cache_hits` were served from the by-embedded-text cache (SPEC §9.1).

### `egr search <QUERY> [--k N] [--path P] [--detail paths|snippet|full] [--per-file N] [--vector-weight W] [--lexical-weight W] [--query-task T]`

Hybrid BM25 + vector, fused with weighted RRF. `k` clamped 1..=100.

- Empty/whitespace query **errors** (exit 1) — it used to return arbitrary
  files ranked 1-2 with a confident score.
- `--path` resolves against `--root`; a vanished path yields `no results`.
- `--detail` controls how much of each hit is emitted (default `paths`):
  - `paths` — rank, line range, leg evidence. No body. The cheap list.
  - `snippet` — plus `match`: a single ~160-char line centred on a query term
    (lexical hits; `synthetic: false`, a true locator) or the first non-blank
    body line (vector-only hits; `synthetic: true`, a preview, not a locator).
    One call to judge a hit; ~2 KB at k=10 instead of ~19 KB.
  - `full` — the whole chunk body (≤2000 chars per hit; **~5K tokens at
    k=10**). Only when a hit is already judged worth reading in full.
  - `--show` is a **deprecated alias for `--detail full`** and warns on stderr.
- `--per-file N` (default 3, `0` disables): post-fusion diversity cap. At most
  N results per distinct path in rank order; rows the cap pushes out are
  **backfilled** at the tail in rank order, so recall never drops — only
  ordering changes. Top-level `suppressed_same_file` counts what the cap
  removed before backfill; `files` counts distinct paths in the output.
- `--vector-weight 0` = lexical only; `--lexical-weight 0` = semantic only.
  Use these to tell which leg answered a query. A zeroed leg does no work at
  all: `--vector-weight 0` builds no embedder (no model load, no query
  embedding, no scan — ~5 ms instead of ~700 ms cold) and opens the index on
  the backend-free read path. Setting both to 0 is an error, since nothing
  could match. `--lexical-weight 0` skips the FTS query.
- Query terms are matched as **prefixes**: `getUser` finds `getUserById` and
  `Http` finds `HttpApiClient`. Porter stemming still applies (`running` finds
  `runs`). The tradeoff is looseness — `cat` also matches `category` — accepted
  because every token must match (AND) and the vector leg sits beside it.

JSON: `{"query","k","files","suppressed_same_file","results":[{"rank","path","line","line_end","legs":{"vector","lexical"},"cosine","bm25","rrf","match"?|"body"?}]}`

Per-result evidence (the part an agent judges a hit on):

- `line`/`line_end` — the chunk's span in the file. A chunk is up to 2000
  chars / ~120 lines; `line` alone is the chunk START and can sit ~119 lines
  from the text that matched. Read `[line, line_end]`, or `match.line` for the
  exact line a snippet centred on.
- `legs` — 1-based rank of this chunk within each leg, `null` when that leg
  did not return it. `{"vector":1,"lexical":null}` = pure semantic hit.
- `cosine` — true cosine to the query vector (query is unit-normalized),
  `null` when not a vector hit.
- `bm25` — FTS5 bm25 score (negated, higher = better), `null` when not a
  lexical hit.
- `rrf` — fusion bookkeeping, `Σ weight/(60+rank)`. **DO NOT THRESHOLD ON
  THIS.** A rank-1 hit found by ONE leg scores 0.0164; a rank-8 hit found by
  BOTH legs scores 0.0294 — the fused number alone ranks the worse hit higher.
  Judge hits on `legs` + `cosine`/`bm25`; `rrf` only explains the ordering.

### `egr status`

No model load; ~2 ms. JSON: `{"root","indexed",…,"model","dim","chunks","paths","vectors","vectors_mismatch"}`.
`vectors` is `consistent | inconsistent | missing`. The verdict compares the
row count **and the dim**: a `vectors.bin` written at a different width is
`inconsistent` even when the counts agree (every cosine would be wrong).
`vectors_mismatch` is a human reason (`"vector dim 256 != model dim 320"`) or
`null` when consistent.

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

# agent loop, one round trip per hit, judge before reading
egr search "where are tokens refreshed" --json --detail snippet | jq '.results[] | {path, line, line_end, match}'

# whole bodies when a hit is already judged (expensive: ~5K tokens at k=10)
egr search "where are tokens refreshed" --json --detail full | jq '.results[] | {path, line, body}'

# index a repo, respecting its ignores
egr index ~/proj --json

# force a specific backend for an A/B
egr --embedder gemma search "q" --json | jq -r '.results[].path'
```
