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
| `--embedder stub\|gemma\|f2llm` | force a backend (default: auto). **`quick` has no index embedder**: the flag selects a model only under `--judge embedder`, and an explicit `--embedder` with the default judge is a usage error (exit 2) naming `--judge embedder`. A persisted `EGR_EMBEDDER`/config `backend` is honored by `search`/`index` and gets one stderr note from `quick`. |
| `--threads <N>` | ONNX intra-op threads, 1..=32. |
| `--attention-units <N>` | `batch × max_len²` budget, >=10000. Lower = less RAM. |
| `--max-tokens <N>` | per-text token cap, 1..=the model's positional ceiling (default 2048; `EGR_MAX_TOKENS`). A text over it is **refused**, not cut. |
| `--allow-truncation` | opt into lossy embedding: cut over-cap text instead of refusing. Flag/env only — never a config key. |
| `--no-daemon` | do not use a daemon (`EGR_NO_DAEMON=1` does the same in the oracle; see the env note below). `quick`'s judge runs in an `egr-gpu --oneshot` child — **slower by design**: every run pays the judge's load, measured 5,628-12,752 ms of judge against 171 ms warm. `search`/`index` refuse it by name when the work needs a real model's embed (this front end has none in process) and work when it does not (`--embedder stub`, or `--vector-weight 0`). |
| `--infer-runtime ort\|burn` | which engine executes the forward. **The judge defaults to `burn` on Vulkan** (the `egr-gpu` binary always links the full fused+autotuned stack) when a usable adapter is found; a fresh index's embedder prefers it too (2.7× warm indexing), and an existing index keeps the runtime it recorded in `meta.runtime`. `--infer-runtime ort` pins the CPU seat back. `burn` runs inside `egr-gpu`, which `egr` execs; there is no CPU burn device (ORT owns the CPU seat), and an explicit `vulkan` with no usable adapter fails with a JSON error naming the adapter. **Not part of the index identity** — but it IS recorded, and a pin that contradicts the index is refused rather than mixed. `EGR_INFER_RUNTIME` is the env form. |
| `--check-burn vs-ref\|vs-ort\|gemma-vs-port\|gemma-vs-ort\|gemma-bench` | numerics gate between runtimes; whole-process mode, no subcommand, executed by `egr-gpu` (the front end execs it). f2llm: `vs-ref` is the ADR-001 gate (burn vs the f32 reference in `bench/f2llm-burn/`, exits 1 below 0.999); `vs-ort` is informational (it measures the int8 export's own distance from f32). gemma: `gemma-vs-port` is the gate against the probe reference at 768, `gemma-vs-ort` the informational q8 comparison at the 256-wide MRL slice, `gemma-bench` the throughput/anchor probe. |

### The front end, the daemon and the oracle

`./egr` is the front end: the Python package in `pyegr/`. `./oracle-egr` is the
same argv surface implemented in Rust, kept only to prove byte parity and
deleted at rc1 (`docs/REMOVAL-rust.md`). `egr-gpu` is the one Rust artifact in
the product: the inference daemon, which `serve`/`--check-burn` exec and which
`search`/`index`/`quick` start when no daemon answers.

- **Auto-spawn.** With no daemon listening, the front end runs
  `egr-gpu serve --detach --no-warm --idle 300 --socket <path>` on the socket it
  would have used, then polls `ping` for up to 10 s. Measured 2026-11-27 on
  `probe/corpus`, k=3: a cold `quick` finished in **11.3 s** (the spawn plus the
  judge's first load) and the next call attached in **0.45 s** with one daemon
  process; the two hit lists are identical once `timings_ms` is removed. A spawn
  that never answers is one refusal naming the socket, the child's exit code and
  its last stderr line.
- `--no-daemon` — **honoured** for `quick`, meaning no socket at any point. The
  static filter is the potion table gather in Python (`pyegr/potion.py`), and
  the judge is one `egr-gpu --oneshot` child per call (`pyegr/oneshot.py`),
  which answers one `Score` frame and exits. The child is `EGR_GPU_BIN`, else the
  `egr-gpu` beside the front end, else a refusal naming both. **Cost is the
  reason it is not the default**, measured 2026-11-26 on `probe/corpus`, k=5,
  hs1 on Vulkan: judge **5,281-7,084 ms** and total **5,385-7,360 ms**, because
  every run pays the model load; the same query against a warm daemon is **197
  ms** of judge, **254 ms** total. The static leg pays for itself too (0.27
  ms/chunk here, 0.67 ms/chunk on `pyegr/`) but that is ~30 ms, not seconds.
  `--no-daemon` also works for `search` where no embed is needed — a stub index,
  or `--vector-weight 0` — and refuses by name for a real model, because the
  one-shot child answers `Score` only. `index` refuses it for the same reason:
  document embeds are paged and have no one-shot transport.
- `--check-burn` — the front end replaces itself with `egr-gpu` and forwards
  argv verbatim; the gate runs there (measured 2026-11-27: `vs-ort` **20.8 s**,
  712 MB peak, min cosine 0.937, f2llm on ort 1,580 ms against burn 15,103 ms).

The env form `EGR_NO_DAEMON` is read by the ORACLE and IGNORED by this front
end. Honouring it would change a working `search`/`index` into a refusal for
anyone who exports it, and this front end has no in-process embedder to fall
back to; `--no-daemon` is the product's switch and the flag alone. That is a
standing divergence from the oracle's env row, recorded here rather than
silently reinterpreted.

## Commands

### `egr serve [--detach] [--idle SECONDS] [--stop [--all]] [--socket PATH] [--no-warm]`

The model daemon (§2.1 of `SPEC.md`). One process holding up to N models —
embedders and cross-encoder scorers, across `ort` and `burn` — behind **one
socket**, scheduling all work onto one serial queue.

- **`egr serve` is an exec, not a wrapper.** The front end replaces itself with
  the `egr-gpu` binary, argv verbatim, before doing any work of its own: exit
  code, stdout and stderr are that process's, and no config is resolved twice.
  The subcommand remains the user surface; `egr-gpu` is the process that holds
  the models.

```bash
egr serve                      # foreground; Ctrl-C to stop
egr serve --detach --idle 300  # background; exits after 300 s idle (default)
egr serve --stop               # stop the running daemon
egr serve --stop --all         # stop EVERY daemon the fleet scan finds
egr serve --socket /run/me/egr.sock   # explicit path
egr serve --detach --no-warm     # start without pre-loading the judge
```

- **The judge is warmed at startup, before the socket answers `ping`.** An
  explicit `serve` (foreground or `--detach`) pre-loads the cross-encoder and
  runs one forward at the shipped 40-pair width, so the FIRST query is warm
  rather than the second: measured on ort, first-call `judge` 2,539 ms cold vs
  1,658 ms warm; on Vulkan, 3,755 ms cold vs 284 ms once warm. It costs a
  ~2.5 s (ort) or ~6.7 s (Vulkan) readiness wait and holds the scorer's memory
  while idle, so `--no-warm` skips it and one stderr line says why. The
  **client-driven auto-spawn always passes `--no-warm`**: it has a 5 s budget
  and warming would exceed it, so a daemon started by a query keeps today's
  behaviour (the first query pays the load). Warming is skipped too when the
  default embedder is the test stub (no judge will be asked for) and when
  `--judge embedder` is the configured judge.
- **A query starts a daemon; only a spawn that cannot happen falls back to a
  one-shot child.** `quick` attaches to a daemon that is already answering, and
  with none it spawns one (`--no-warm`, 300 s idle) — that query pays the judge's
  load, the next one is warm. Measured 2026-11-26, `probe/corpus` k=3, first then
  second call: **6,041-6,401 / 273-317 ms** total on Vulkan (judge
  **5,918-6,005 / 171-175**) and **2,555 / 978 ms** on ort (judge 2,426 / **875**).
  When the daemon cannot be started at all (no `egr-gpu` beside `egr`, an
  unusable socket path, a spawn that never answers) `quick` still answers:
  `egr-gpu --oneshot` loads the scorer, answers one `Score` and exits —
  5,628-12,752 ms of judge, because every such run pays the load. `--no-daemon`
  forces that slower path deliberately.
- **Models load lazily beyond that, one per `(model_id, runtime)`.** A fresh daemon holds
  **nothing**; the first request for a model pays that model's load (the same
  cold cost as in-process), and every later request is warm. The runtime is
  part of the residency key, not a property of the process: `f2llm-80m-q8` on
  ort and `gemma-2-q8` on burn are two residents in one process, and the same
  weights could be held twice. That is deliberate — ort and burn vectors are
  not comparable, so a burn client must never land on an ort resident. A
  `runtime` the model does not ship is refused naming the model; `burn` with
  no `egr-gpu` binary (or no usable Vulkan adapter) is refused by name.
- **A client attaches to any model the daemon can SERVE, not only to its
  configured default.** `ping` carries `servable` (every embedder identity this
  build could load on demand, one row per model × runtime, gated on the weights
  actually being on disk) and `residents` (what is loaded right now). So
  `--embedder gemma` against a daemon whose default is f2llm **attaches** and
  lazy-loads, instead of failing to spawn and paying the load in-process —
  measured 2,428 ms before this, `embedder_load: 0` and 179 ms warm after.
  `model_id`/`dim` on `ping` still name the daemon's *default*, because `status`,
  `stop` and `--stop --all` use them to identify a daemon; they are not a
  statement about what it can serve. A model the daemon does **not** advertise is
  refused by name, listing what it holds: `socket … cannot serve model 'B' on
  ort; it holds: …`. An older daemon that omits `servable` is treated as
  single-model, which is the pre-existing strict equality rule.
- **`egr status --json` reports what is resident**, with `model`, `kind`
  (`embedder`/`scorer`), `model_id`, `runtime` and `idle_s` per entry. With one
  socket this table is the only way to see that both backends are loaded. RSS
  is **not** broken out per model: every resident shares one heap and the
  weights are mmap'd, so a per-model RSS figure would be a fabrication. The
  process total is reported instead.
- **`--idle` is per model, not global.** A daemon serving an embedder and a
  judge does not free the judge because a bulk index run stopped asking for it.
  `--idle 0` disables eviction.
- **`--stop --all` stops the whole fleet.** The same socket-dir scan as
  `status --fleet`: every node that ANSWERS `stats` is reported (path,
  models, pid, RSS) and then asked to `shutdown` — one request per daemon,
  reported one per line. Nodes that do not answer are skipped by name and
  left alone (a refused node may be a daemon mid-start; removal decisions
  belong to the per-socket `--stop`/bind, not to a sweep). Zero daemons is
  exit 0 with `serve: no daemons running`. `--all` is mutually exclusive
  with `--socket` — a sweep decides its own targets; `--socket` pins the
  stop to one daemon (the `drop <path>|--all` no-guessing rule). Daemons
  on an explicit `--socket` outside the default dirs are NOT swept.
- **One instance per socket.** The socket `bind()` is the mutex; a second
  `serve` on the same socket finds it and **exits 0** with a message naming it —
  the daemon the caller asked for already exists, so that is success, not an
  error. A refused socket node is reclaimed only when it is *also* a socket
  **and older than the 2 s start grace** — a younger refused node is presumed
  to be a daemon mid-start (`bind()` done, `listen()` not yet) and is left
  alone, with a message saying so. `serve --stop` applies the same gate
  before removing a refused node. This closes the start-window race where a
  competing `serve` could unlink a live daemon's node and leave two daemons
  on one path (~875 MB stranded).
- **A daemon that loses its socket path exits loudly.** If another process
  unlinks a running daemon's node and rebinds the path, the daemon notices
  within ~1 s, logs `socket path … was replaced — this daemon's node was
  unlinked; exiting` and exits: it is unreachable by that point, and exit
  frees its memory instead of squatting on it.
- **Scheduling is its job, not the caller's.** One session, **one serial queue,
  all cores per call** (§2.1, measured). Control ops (`ping`, `stats`,
  `shutdown`) are answered on the listener thread, so `status` and `--stop`
  never wait behind an index batch.
- **No per-request state.** No store handle, no result cache, no path memos, no
  corpus in RAM. `rss_mb` is flat under sustained load — that is the property
  the daemon exists for, not a lower peak.
- **Clients never require it.** `search` and `index` auto-spawn and fall back to
  in-process if anything about the daemon fails, with one stderr line naming the
  reason. `--no-daemon` / `EGR_NO_DAEMON=1` skips it entirely.
- **The embed deadline is payload-derived, not a constant.** One round trip is
  bounded by `max(30 s, approx_tokens / 480)` where `approx_tokens` is the
  request's bytes / 3. The 30 s floor is the measured single-page cost; the
  slope is 4× slower than the measured 1,935 tok/s. Why a constant was wrong:
  `search` sends one ~15-token query (milliseconds), while `index` sends a whole
  `VecBatch::MAX` page — up to 64 × ~700 tokens = **44,800 tokens = 23.2 s**,
  which is 77% of a fixed 30 s budget, and `--chunk-max-chars 20000` or dense
  text exceeds it outright. Both directions use the same deadline, because the
  response has to travel back too.
- **A deadline that expires mid-index continues, it does not abort.** The
  daemon is alive and was probably still computing; this page was simply too big
  for its budget. The page is re-embedded in-process (one model load for the
  run, not one per page) and indexing carries on, so the run stays correct.
  The first expiry also **abandons the daemon for the rest of the run**: the
  deadline is already payload-derived with a 4× margin at the measured
  1,935 tok/s, so a second expiry can only mean the daemon is not keeping up
  on this machine and re-probing it would burn another full deadline per
  page (~139 s on the stated low-end target) to save at most one round
  trip. The cost is a duplicate embed of that page, and the stderr line says
  so — this is the one fallback that is *expected*, and it is deliberately
  the only failure that does not end the command. A refusal (model mismatch,
  protocol error) still fails loudly.
- **Observable**: `egr status` reports the daemon's pid, uptime, socket and RSS.
  Nothing about it is hidden state.

**Socket path.** `$XDG_RUNTIME_DIR/egr/daemon.sock` when that is usable, else
`/tmp/egr-<uid>/daemon.sock`, else the explicit `--socket` (or `EGR_SOCKET`,
which clients read too). Directories are created `0700` and owned by the user;
the socket is `0600`.

The name is **fixed, not per model**, and that is the point: one daemon holds
many models, so a name derived from any one `model_id` would be a lie about
what lives behind it — and it made `status`, `stop` and `detach` each have to
guess which model's name to look for. They no longer guess: every site resolves
the same path through `daemon::socket::resolve`, so `detach` cannot hand a
child a path the parent would not find. The runtime suffix that used to keep an
ort client off a burn daemon is gone with it — `(model_id, runtime)` is now the
residency key inside the daemon, which is where that separation belongs once
there is only one socket to connect to.

**This is process state, not index state.** SPEC §2.7 forbids a *read* from
creating `<root>/egr/`; a socket under `$XDG_RUNTIME_DIR`/`/tmp` names a running
process and disappears with it, so `egr search` may create that directory. It
never touches the index to find a daemon.

**Protocol.** One request per connection: a 4-byte big-endian length prefix then
UTF-8 JSON. `embed` requests carry the ceremony-decorated `texts` (the client
applies `title: …`/`Instruct: …`, so the §9.1 cache key is identical on both
paths) and the client checks the `model_id` echoed by `ping`. Daemon responses:
`{"vectors":[[…]],"dim":N}`, `{"version","model_id","pid","uptime_s","dim"}`,
`{"pid","uptime_s","rss_mb","requests_served","model_id"}`,
`{"ok":true}`. Failures are `{"error":{"message","hint"}}` in the same shape the
CLI uses on stdout.

**Latency effect** (measured, f2llm-80m, coldwarm 128 chunks, v0.5.3): a cold
in-process search pays `embedder_load` 479 ms of a 487 ms total; a warm
daemon-served search is **4–12 ms** with `embedder_load: 0, via_daemon: true`.
That 40–100× gap is the entire reason the daemon exists.

### `egr index <PATH> [--force] [--no-ignore] [--dry-run] [--chunk-max-chars N] [--doc-title none|file|parent]`

`--chunk-max-chars` is clamped to 500..=20000; must also fit the token
limit — see `--max-tokens` (the default 2048-token limit caps this at
2016 chars).

Incremental by size+mtime+content-hash. Prunes vanished files. Live progress on
a tty (suppressed by `--json`/`--quiet`/non-tty).

- `.gitignore` / `.ignore` / `.rgignore` respected.
- **Naming a path explicitly always indexes it**, gitignored or not
  (`egr index .env` works).
- `--no-ignore` walks everything.
- `--force` wipes first; required after a **model** change (the swap gate
  refuses to mix models). Since 0.8.0 it is **no longer required after a
  chunking/ceremony change**: the files-table skip key carries a ceremony
  digest (`ceremony::document_digest`) covering `--chunk-max-chars`,
  `--chunk-overlap-lines` and `--doc-title`, so a changed value re-chunks
  and re-embeds on its own (only genuinely new texts reach the model; the
  §9.1 cache serves re-chunked-but-identical texts for free). A row from a
  pre-0.8.0 index has no digest and therefore always re-embeds once —
  never a silent skip.
- **The chunk cap is checked against the model's token budget BEFORE any
  embedding.** A char cap is not a token cap, and a model's limit is in
  tokens: with the default 2048-token limit, any `--chunk-max-chars` above
  2016 is refused up front with the arithmetic (chars ÷ the measured
  chars/token floor, plus ceremony) and the three ways out — a smaller cap,
  `--max-tokens`, or `--allow-truncation`. Before 0.9.0 the cap was the
  advertised knob and a large value silently cut the tail of every chunk
  (the loss surfaced only as a warning inside the backend, which is
  invisible when the model lives in the daemon's `serve.log`).

`--dry-run` answers "what would this cost?" and **writes nothing**: no store,
no vectors, no `<root>/egr/` (constraint 7 — a read never creates state), and
no model load. It runs the same walk, the same per-file filter and the same
chunker as a real run, so `files_would_update` and `chunks` are the numbers the
run would produce — verified by running both on one tree.

- `chunks`/`bytes` count only what a real run would **embed** (files whose
  size/mtime/hash/ceremony digest are unchanged are skipped, exactly as the
  real run skips them), so a warm tree honestly reports `0 chunks` next to
  its `files_unchanged`.
- `cached_vectors` is the number of embeddings already stored for this model
  (rows in `chunk_vectors`), i.e. what a rebuild would not pay for. On a fresh
  root it is `0` because there is no database to ask.
- `est_seconds` is the **shipped throughput model** (`quick`'s census:
  `projected_seconds` with the static leg's measured 880 chunks/s plus the
  walk term), not a measurement of your machine's embedder. Treat it as an
  order of magnitude; a real run's `timings_ms.embed` is the truth.
- Tokenisation losses are **not** predicted: that needs the model, and this
  command deliberately loads none. The §9.8 chunk-cap preflight **is** applied
  (it reads the model's limits table and env, not its weights), so a cap the
  real run refuses is refused here with the same arithmetic.
- `--force --dry-run` is a **usage error** (exit 2): `--force` exists to wipe an
  index and a dry run writes nothing, so the pair has no meaning to guess.

JSON: `{"dry_run":true,"wrote":false,"root","target","model","files_seen","files_would_update","files_unchanged","chunks","bytes","cached_vectors","est_seconds","skipped":{"binary","too_big","non_utf8","failed"},"timings_ms":{"walk","total"}}`

Human mode prints one `dry run: N of M files would be embedded | … | nothing written` line to stderr; `--dry-run --json` exits 0 with the object above.

JSON (real run): `{"root","files_seen","files_updated","files_unchanged","chunks","seconds","model","pruned","cache_hits","cache_misses","cache_pruned","embed_calls","truncated","timings_ms":{"walk","embed","vectors","embedder_load","session_load","tokenizer_load","store_open","daemon","fallback_pages","via_daemon","total"},"skipped":{"binary","too_big","non_utf8","failed"}}`

`daemon`/`via_daemon` mean the same as in `search`: an `index` whose embedding
ran in the daemon reports `embedder_load: 0, via_daemon: true`, and `embed`
still measures the inference (it includes the socket round trip, which is the
only way to see the cost from here). `fallback_pages` is the mixed-provenance
flag: `via_daemon: true` means the run **started** on the daemon, not that
every vector came from it — if a page exceeded the daemon's round-trip
deadline, that page and every page after it were embedded in this process, and
`fallback_pages` counts them. `fallback_pages > 0` together with
`embedder_load: 0` means a model *was* loaded in this process after the
switch, so `embed`/`total` are **not** a clean daemon measurement for that
run. Cache identity is unchanged: the §9.1 key
is the blake3 of the ceremony-decorated text, which the client produces on both
paths, so re-indexing through the daemon and in-process agree (`cache_hits`
proves it: 53 hits / 0 misses either direction on a warm root).

`skipped` names every skip by category (SPEC §2.5: every skip is counted and
named — these numbers used to reach stderr only, so a machine caller could not
tell `12 files skipped as binary` from a clean index). All four keys are always
present; a zero is literal. `too_big` is the >32MB class. Human mode still
prints the same per-category `warning:` lines on stderr.

`cache_misses` is the number of chunks embedded this run (0 on a warm re-index);
`cache_hits` were served from the by-embedded-text cache (SPEC §9.1).
`embed_calls` is the number of `embed_batch` calls those misses produced — 0 on
a warm re-index, so "nothing was embedded" is checkable without a stopwatch.

`truncated` is how many texts the token cap CUT during this run (always present,
`0` on a clean run — the same zeros contract as the cache counters). It is
nonzero only with `--allow-truncation`; without that flag a text the cap would
cut is a hard error instead, and the refusal names the file and the arithmetic.
The count travels from the daemon when one embedded, so a daemon-run index
reports the same number an in-process run would.

Since 0.8.0 those zeros are a *complete* no-op proof: the files-table skip
key carries a ceremony digest (`--chunk-max-chars`, `--chunk-overlap-lines`,
`--doc-title`; see `ceremony::document_digest`), so `files_updated: 0` means
nothing changed — content, ceremony or model. A changed knob on the same
tree reports `files_updated > 0` and never exits 0 with the flag silently
ignored. Re-chunked texts that are literally identical (a tiny file that fits
both caps) legitimately show as cache hits; only genuinely new texts reach
the model.

`timings_ms` is integer milliseconds per stage, always present (SPEC §2.5):

| key | covers |
|---|---|
| `walk` | directory scan + per-file read/chunk/store + vanished-file prune |
| `embed` | inference inside the vector rebuild (`embed_calls` batches) |
| `vectors` | cache probes, fp32 spill, int8 quantize + EGR2 write/fsync, cache prune |
| `embedder_load` | backend construction (session + tokenizer + identity) |
| `session_load` / `tokenizer_load` | the split inside `embedder_load` |
| `store_open` | SQLite open + schema/meta check |
| `daemon` | socket round trips (0 when in-process) |
| `fallback_pages` | pages embedded in-process after the daemon's deadline expired mid-run (0 = every page came from the daemon) |
| `total` | the whole command |

These do **not** sum to `total` by design. `walk` is the sum of its own three
phases, not a span, so the load and store open that happen between them are not
billed to it. The residual is `--force`'s wipe, output formatting and process
teardown. `seconds` is unchanged in meaning (file loop through end of command)
so existing thresholds keep working; `timings_ms` is the refinement.

Human mode prints one extra stderr line after the `indexed:` summary:

```
timings: walk=69 embed=15 vectors=77 embedder_load=0 store_open=3 total=166
```

Suppressed by `--quiet` and by `--json` (where the numbers are inside the object).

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
    `match.locator` (additive since 0.9.0) names the strength of the claim in
    three states, and `match.synthetic` is now DERIVED from it
    (`synthetic == (locator == "preview")`), so the two can never disagree:
    - `"term"` — the lexical (BM25) leg independently supported this chunk, so
      the token occurrence is part of *why* it ranked. This is the old
      `synthetic: false`.
    - `"occurrence"` — a rerank/static-scored hit where a query token genuinely
      occurs in the chunk body, at a line we can name. **The token is not why
      the hit ranked** (the judge scored slice semantics), only that it is
      there; inside a ≤120-line chunk it can sit in an unrelated corner. Filter
      on `locator == "term"` when a line must be the answer, accept
      `"occurrence"` when a hint is enough.
    - `"preview"` — no query token occurs in the body (a paraphrase): the
      first non-blank line, not a locator at all. This is the old
      `synthetic: true`, and `quote` is `null` here.
    `match.quote` is the **complete source line** that `match.line` refers to,
    copied byte-for-byte from the indexed chunk (additive since 0.9.0), hard
    capped at 200 chars with `match.quote_truncated: true` when capped — the
    cap cuts on a char boundary and leaves a PREFIX, never an elided or
    reflowed string. `quote` is what you can quote back at a user without
    opening the file; `match.text` above it is a RENDERING and is not: its
    window is re-centred, `\n`/`\r` are flattened to spaces and `…` marks
    trimmed ends. `quote: null` when there is no honest line to point at — the
    preview case, where `match.line` is the chunk start while `text` came from
    the first non-blank line further down; quoting the start line there would
    attach a line the hit never found.
  - `full` — the whole chunk body (≤2000 chars per hit; **~5K tokens at
    k=10**). Only when a hit is already judged worth reading in full.
  - `--show` is a **deprecated alias for `--detail full`** and warns on stderr.
- **Freshness on every hit, at every `--detail` level** (additive since 0.9.0):
  `stale` is one of `"fresh"`, `"changed"`, `"deleted"`, `"unknown"`, and
  `indexed_mtime` is the file mtime (unix seconds) the index recorded when that
  chunk was built. `search` stats each cited path **once per run** and compares
  against the stored `mtime`/`size`:
  - `fresh` — live mtime (whole seconds) and size both match;
  - `changed` — the path exists but either differs; the stored line numbers may
    have moved, so treat the citation as historical;
  - `deleted` — nothing at the path, or a parent component is now a file;
  - `unknown` — the stat failed for any other reason (permissions, I/O error,
    symlink loop) and the reason was printed on stderr. This is never collapsed
    into `fresh`: a fact we cannot check is not a fact we may claim.

  What it does **not** claim: a `stat` cannot see content. Same size and same
  mtime second with different bytes (an older copy restored with `cp -p`, a
  build rewriting a file inside the same second) reads `fresh` — the honest
  answer for what a stat can prove, and the reason this is disclosure rather
  than verification (verifying would mean reading every hit). A read never
  creates state (constraint #7): this path only stats files that already exist
  and never creates `<root>/egr/`. Cost: one `stat` per distinct path, ~2 µs
  each — unmeasurable against a search.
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
- A query longer than the model's token cap is **refused** (exit 1) unless
  `--allow-truncation`: a cut query is a search for different words than the
  caller typed, and the answer would look confident. The refusal says
  `refusing to embed the query` and names the limit.
- `--query-task` is **query-side ceremony only**: it shapes the query
  embedding, never the indexed documents, so changing it does not invalidate
  an index (and is deliberately absent from the ceremony digest that governs
  re-indexing). `index` records the task it ran under in the index meta, and
  a `search` whose effective task differs from the recorded one prints a
  stderr **warning** — mixed use is allowed (it degrades recall for
  asymmetric models; it is never a correctness lie), but it is never silent.
  An index built before 0.8.0 has no recorded task, which is "unknown" and
  never warns.

JSON: `{"query","k","files","suppressed_same_file","results":[{"rank","path","line","line_end","stale","indexed_mtime","legs":{"vector","lexical"},"cosine","bm25","rrf","match"?|"body"?}],"timings_ms":{"embedder_load","session_load","tokenizer_load","store_open","query_embed","vector_scan","lexical","resolve","daemon","fallback_pages","via_daemon","total"}}`

with `match`, when present:
`{"line","text","synthetic","locator","quote","quote_truncated"}`.

A no-result run is the same shape with `"results":[]`, `"files":0` — a
successful, parseable answer (exit 0), never the bare text `no results` in
`--json` mode (that text is human-mode output only; before v0.7.1 it leaked
into `--json` and broke `JSON.parse` on a successful exit). `timings_ms`
keeps the zeros contract on these early returns: all keys present, `0` for
stages that did not run.

`timings_ms` is always present, integer milliseconds, `0` for a stage that did
not run (SPEC §2.5). That zero is the point: with `--vector-weight 0` an agent
asserts `embedder_load == 0 && query_embed == 0 && vector_scan == 0` and has
proof no model was loaded — a regression that loaded the model on lexical-only
queries was previously invisible because only the aggregate time moved. With
`--lexical-weight 0`, `lexical == 0`.

**Resolution caveat:** the unit is integer milliseconds, so a stage that did run
but took under 1 ms also reports `0`. On a small index (≲200 chunks) `lexical`,
`vector_scan` and `resolve` are routinely sub-millisecond and therefore `0` even
on a hybrid run. Disambiguate with the surrounding keys: a `0` that means
"elided" comes with `embedder_load == 0` (no backend), whereas a genuine hybrid
run has `embedder_load > 0`. The elision proof is reliable; the per-stage
values on tiny corpora are not resolvable at this unit.

| key | covers |
|---|---|
| `embedder_load` | `build_embedder` (0 when the vector leg is elided) |
| `session_load` / `tokenizer_load` | the split inside `embedder_load` |
| `store_open` | `Store::open` / `open_existing` |
| `query_embed` | query ceremony + tokenize + one inference (0 when elided) |
| `vector_scan` | mmap scan (0 when elided) |
| `lexical` | FTS5 query (0 when elided) |
| `resolve` | id → path/line rows + body reads for `snippet`/`full` |
| `daemon` | socket round trips to the daemon (0 when in-process, and 0 when connected but nothing was embedded) |
| `fallback_pages` | pages embedded in-process after the daemon's deadline expired mid-run (0 = the daemon answered everything it was asked) |
| `via_daemon` | boolean: **the run started on the daemon** — not a promise that every vector came from it. With `embedder_load: 0`, `via_daemon: true` and `fallback_pages: 0` the daemon served them all and the load happened in another process; `fallback_pages > 0` with `embedder_load: 0` means some vectors were embedded locally after the deadline expired, so the timings are not a clean daemon measurement |
| `total` | the whole `search` command |

`via_daemon` is a boolean, the only non-integer in `timings_ms`, and it
reports **how the run started** (the arm `backend::select` chose), not where
every vector ultimately came from. `embedder_load` becomes `0` when the daemon
served the vectors: the load
happened in another process, and 0 is exactly the "this stage did not run
*here*" value the rest of the block already uses. A cold run that had to spawn
a daemon shows the daemon's own ~500 ms load in the `total` residual
(`via_daemon: true`, `embedder_load: 0`, stages summing well below `total`).
The one case where that pair understates local work is a mid-run fallback,
and `fallback_pages` exists to name it: `fallback_pages > 0` means a model was
loaded in this process after the first expired deadline, so treat `embed` and
`total` as mixed-provenance, not as daemon timings.

`total` covers the command, not the process: clap parsing, config load and
startup before dispatch are outside it, so a cold `total` smaller than the
wall-clock time you measured is expected — the difference is those stages.
`session_load + tokenizer_load <= embedder_load`; the remainder is artifact
identity/verification and ORT environment setup.

In human mode the same numbers go to **stderr** as one line, never stdout:

```
timings: embedder_load=274 store_open=1 query_embed=12 vector_scan=3 lexical=1 resolve=2 total=298
```

Suppressed by `--quiet` (and in `--json` mode, where they are inside the object).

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
  In the `quick` JSON the same `rrf` field is emitted for parser parity, but it
does **not** explain quick's ordering either: `quick`'s output order comes
from the decided leg's score (f2llm rerank cosine, or potion static cosine
under `--fast`), not from the fusion sum.

### `egr quick <QUERY> <PATH> [--k N] [--detail paths|snippet|full] [--per-file N] [--fast] [--judge hs1|embedder] [--locator off|pick|maxsim-rrf] [--budget SECONDS] [--rerank-slice-words N] [--union-cap N] [--static-depth N|auto] [--bm25-quota N|auto] [--no-ignore]`

One-shot semantic retrieval over a tree that has **never been indexed**: walk
it, chunk it, rank, print, exit. No index directory, no persistent state,
nothing written into the target tree (SPEC §2.7). For foreign trees you will
not query twice — a dependency, an extracted archive, someone else's repo —
where `egr index` costs ~5 min and the cache cannot help.

Peak RSS is **O(retained text + model + vectors)** and the retained-text term
is hard-bounded by `--max-bytes` (default 64 MB): a pass-1 census retains
nothing and aborts the walk the moment either guard trips, so a 15 GB tree is
refused in ~1 s at flat memory instead of being read into RAM first.

Two stages. A tiny static filter (`potion-code-16M-v2`, 16 MB, ~880 chunks/s)
scores EVERY chunk; a candidate set (static top 15/25 ∪ BM25 top 10, deduped,
capped at 28) is then **judged** over ~110-word slices in ONE batched call.

**`--judge`** (env `EGR_JUDGE`, default `hs1`) selects the stage-2 model:

- `hs1` (default) — `hs-rerank-1`, a **cross-encoder**. Each `(query, slice)`
  is tokenized as a PAIR (the tokenizer's own `<bos> A <eos> B <eos>`
  template; no `query:`/`document:` prefixes) and yields ONE raw logit, and
  the candidate list is ordered by that logit descending. Raw, never
  squashed: a sigmoid would compress exactly the gaps that do the ordering.
  Measured on this repo's probe corpus (50 queries, real `egr quick`
  invocations): **36/50 top-1, 40/50 top-3, MRR .7770**, against f2llm's
  **30/50, 38/50, .7134**. hs1 orders better and **finds fewer**: 45 of 50
  documents in the top 10 against f2llm's 48, so never quote top-1 without
  the recall side. It needs `models/hs-rerank-1/` (195 MB). If those artifacts
  are
  absent and hs1 was NOT explicitly asked for, the run falls back to
  `embedder` with one stderr note; an explicit `--judge hs1` fails naming the
  missing files.

  **hs1 runs on the GPU by default** (`--infer-runtime` overrides). The judge
  seat resolves to burn + Vulkan when the shipped build carries it and a
  Vulkan adapter is usable; otherwise it falls back to ort with one stderr
  line naming the reason, never a panic and never a multi-second stall. The
  burn path reads the F16 `model.safetensors` (a second rendering of the SAME
  weights, twice the bytes). It was built for **system RAM**, not speed — but
  it wins on both, which is why it is the default. `--infer-runtime ort` is
  the escape hatch (and the only CPU story: burn has no CPU device).
  Measured end-to-end on this box (`quick`, `probe/corpus`, `--k 8`, judge
  resident in one daemon, identical 8-hit ranking): **530 MB daemon RSS on ort**
  against **240 MB on burn-Vulkan**, at **+1760 MB of VRAM**, and the judge is
  **~5x faster warm** (830-891 ms against 159-179 ms). The FIRST scored request
  after a load pays **~16.6 s** of one-time per-shape autotune/shader compile
  (burn-wgpu, persistence off), so a latency-sensitive caller should warm the
  seat rather than measure from cold. A CPU run is `--infer-runtime ort`.
  The two runtimes are numerically gated against each other — 24 queries / 72
  pairs, logit cosine 0.9999937, ranking agreement 24/24 EXACT, max |logit
  delta| 7.6e-2, where the residual is ORT's uint8 vocabulary table and not the
  port (burn matches a forward on the same F16 weights to 7 significant
  figures). The burn path calls `malloc_trim(0)` after every forward: without it
  glibc keeps the staging arena and the daemon measured 489 MB RSS — *worse*
  than ort — for the same scorer. Numbers and harness: `bench/hs-rerank-1/gpu-gate/`.
- `embedder` — the configured embedder (`f2llm`/`gemma`) embeds the query and
  each slice and ranks by cosine, in one `embed_batch` call — the pre-hs1
  behaviour and the **rollback**.

  Both judges now run through the daemon when one is available: `hs1` as a
  `Score` request, `embedder` as an `Embed`. Measured on `probe/corpus`, hs1
  warm through the daemon is **805-826 ms total** against **1817-2531 ms**
  in-process, because the daemon keeps the cross-encoder loaded instead of
  paying its ~820-1350 ms load per invocation (`judge_load: 0`,
  `via_daemon: true` in `--json`). With no daemon — or with
  `--no-daemon`/`EGR_NO_DAEMON=1` — both fall back in-process and the
  `judge_load` cost comes back; that is the documented fallback, not a
  degradation. `timings_ms.judge` is the scoring time alone, separate from
  the embedder leg.

A cross-encoder is **not** an index embedder: it emits no vector, so it can
never fill `vectors.bin` and its identity never enters `model_id`. `hs1` is
deliberately not a valid `--embedder`/`EGR_EMBEDDER` value.

**`--embedder` and `EGR_EMBEDDER` in `quick`.** `quick` has no index embedder:
stage 1 is always the fixed `potion-code-16M-v2` static filter and stage 2 is
the judge, which reads the configured embedder **only** under
`--judge embedder`. So the selection has exactly one consumer, and the three
config tiers are treated differently on purpose:

- `--embedder X` with a judge that is not `embedder` is a **usage error
  (exit 2)**, naming `--judge embedder` in the hint. It was accepted and
  silently discarded before 2026-11-23: `quick … --json` and the same with
  `--embedder gemma` returned byte-identical hits and cosines (`chunker.rs`
  0.7417 in both, `embedder_load: 0` in both).
- `EGR_EMBEDDER` and a config-file `backend`/`embedder` are **persisted** state
  that `search` and `index` legitimately use, so they never fail a `quick`
  call; they emit one stderr line (suppressed by `--quiet`, absent for `auto`,
  which is the absence of a selection).
- `--judge embedder` **consumes** the selection: `--judge embedder --embedder
  gemma` ranks by gemma's cosine exactly as before, and default output with no
  flag/env is byte-identical to the pre-gate binary.

This is the same rule shape as `EGR_EMBEDDER=hs1`, which is refused with a
message naming `--judge hs1`: a documented knob that quietly does nothing is a
bug of the `line` vs `match.line` class, and the remedy is to name the flag
that does what the caller meant.

Query-shape routing is deterministic: identifier-ish queries (`/`, `::`,
snake_case, camelCase, SCREAMING, error codes, and a `.` **between names** —
`registry.example.com`, `html.parser`) get depth 15 + BM25; natural language
gets depth 25 and the semantic side leads (equal-weight fusion measured 4× worse
on paraphrases — BM25 scores zero there and dilutes). A sentence period is not a
separator: `Where is the config file.` and `Where is the config file?` route the
same way.

**NL queries on large corpora route to depth 40 + union-cap 40.** The
threshold is `n_chunks >= 2 * union_cap`, where `union_cap` is the cap the deep
route will actually use — 40, so **80 chunks at the shipped settings** (not 56).
An explicit `--union-cap N` moves the threshold to `2N` along with the cap.
Deciding the threshold against the shallow cap (28) would deepen a 56–79 chunk
corpus into a 40-slot union that the static leg alone fills, which is the
configuration measured as harmful; that band now runs depth 25 / cap 28.
Measured (`bench/depth-gate/`): explicit `--static-depth 40 --union-cap 40` on
CoREB gave found@10 **112/120 vs 103**, McNemar +9/−0, p = 0.0039, all nine
recoveries from the known misses, zero churn; the same flags on the probe
(~50 chunks) gave **44/48 vs 45**. What that probe loss is **not**: BM25
displacement — the NL route sets `bm25_quota = 0`, so that leg is not running,
and the banked A2 arm agrees (`--bm25-quota 10` on the shipped route: CoREB 112
vs 112). The real justification is the probe's 44 vs 45. The conditional keeps
both results. **The cap rises with the depth** (40, not 28) because the measured
arm used cap 40 and a cap-28 truncation would cut candidates at static ranks
29–33 of the widened band. An explicit `--static-depth` / `--union-cap` still
overrides everything, for both query shapes.

**A query longer than 6 words is natural language, whatever tokens it
contains** — fixed 2026-11-20 (`src/quick/route.rs:identifierish`). Before the
fix, two triggers judged the WHOLE query: `mixed_case = has_upper && has_lower`
(true for any capitalised English sentence) and `'.'` as a path separator (true
for any sentence ending in a period). Measured: CoREB's 120 natural-language
queries routed identifier-ish **120/120, NL 0/120** — the NL leg was unreachable
for exactly the queries it exists for, and a real user typing "Where is the
config file?" got the identifier leg. Unflagged CoREB output matched
`--static-depth 15 --bm25-quota 10` on 5/5 queries and differed from `25/0` on
4/5. Scoping the token tests per-word was tried first and was **not** enough:
prose legitimately contains `hubs_count` and `scores[i]`, so 115/120 still
routed identifier. Length, not token content, is what separates the shapes.
After the fix CoREB is 120/120 NL and every genuine identifier shape
(`getUserById`, `HTTP_502`, `max_chars`, `access_token refresh_token`,
`docker push registry.example.com`) still routes identifier. The probe routes
**13** of its 50 queries identifier-ish — down from **18** before the word gate
(`Matryoshka leading coordinates`, `180 C 35 minutes`, `Out of memory: Killed
process`, `Failed password for invalid user`, `Call Trace` left with it), so the
number is the same as before only if you do not check the membership.
`EGR2 calibration scales` is one of the 13 and is held only by the all-caps
branch: an acronym is a lexical token and the identifier route is the one
carrying the BM25 quota. Measured on `probe/corpus` at k=25, `EGR2 calibration
scales` answers `store.rs` at rank 1 (depth 15/quota 10, and 25/10) and is
ABSENT without the BM25 leg (25/0, 40/0) — so routing acronyms to NL would cost
that answer.

**Ranking knobs (six flags; each has an `EGR_`-prefixed env twin, and a flag
beats the env beats the default).** `--judge` selects a MODEL; the rest are
candidate-selection / input-shape knobs. None is ceremony: `quick` is a
no-index, read-only path that persists nothing, so none of them enters
`ceremony::document_digest` — including the judge, which embeds nothing at
all (a judge change must never force a re-index).
- `--judge hs1|embedder` (default `hs1`; env `EGR_JUDGE`): the stage-2 model,
  described above. Junk is exit 2 naming both arms, never a silent fallback.
- `--locator off|pick|maxsim-rrf` (default `off`; env `EGR_LOCATOR`): a static
  per-token window locator over the potion table that can change **which text
  the judge reads** and/or **reorder** rerank candidates. It is judge-agnostic:
  it composes with `--judge hs1` and `--judge embedder` alike, and it never
  changes the `judge`/`judge_load` fields.
  - `off` — today's behaviour, and byte-identical to it. The 16 MB table is
    never opened (`timings_ms.locator` is 0).
  - `pick` — a candidate whose chunk is longer than one 32-token window is
    judged on its **located window** instead of the head slice; short chunks
    are unchanged. One judge draw per candidate, so the cost is **exactly 1.00×**
    the judged pairs of `off`. Measured on the probe corpus: **47/48 found@10,
    35/48 top1, 0.8083 MRR** against `off`'s 45/36/0.8133.
  - `maxsim-rrf` — keeps today's slices and **adds a second judged text** (the
    located window) for every windowed candidate, then fuses the two judge
    orders with RRF (k=60). Measured **46/48 found@10, 36/48 top1, 0.8154 MRR**.
    **Cost is `1 + windowed/total` judged pairs** — 1.36× on the probe corpus
    (379 windowed of 1021 candidates), and exactly 2.00× on a corpus where
    every candidate is windowed. `timings_ms.judge_pairs` reports the real
    figure per run; do not infer it from the flag name.

  All three modes are **reorder-only**: `quick` persists nothing, so
  `--locator` is excluded from `ceremony::document_digest` for the same reason
  `--union-cap` is (memory #3147). Junk is exit 2 naming the three values.
  There is deliberately **no** mode that ranks by the raw static MaxSim score:
  that shape measured 27/48 top1 and 44/48 found — worse than the shipped
  default — so it is a documented null in `bench/`, not a knob.
- `--rerank-slice-words N` (default 110; env `EGR_RERANK_SLICE_WORDS`): rerank
  slice length in words. **`0` reranks the WHOLE chunk** (no slicing). This is
  the one that changes the text reaching the embedder (slices are embedded) — it
  is exempt from the ceremony digest only because `quick` writes no cache. A
  negative value is a usage error (exit 2).
- `--union-cap N` (default 28; env `EGR_UNION_CAP`): cap on the deduped
  static ∪ BM25 candidate union. Must be `1..=200`; out of range is exit 2 with
  the reason. The NL-on-large-corpora route raises it to 40 (see above), and the
  deep-routing threshold is `2 ×` whichever cap applies — an explicit N moves
  the threshold to `2N`.
- `--static-depth N|auto` (default `auto`; env `EGR_STATIC_DEPTH`): static
  (potion) candidate depth. `auto` routes by query shape (15 identifier /
  25 natural language / 40 on a large-corpus NL query); an explicit N (>= 1)
  overrides both shapes.
- `--bm25-quota N|auto` (default `auto`; env `EGR_BM25_QUOTA`): BM25 candidate
  quota. `auto` routes by shape (10 identifier / 0 natural language); an
  explicit N (0 disables the transient FTS build) overrides both.

- Result shape is `search`'s contract exactly (`query`, `k`, `files`,
  `suppressed_same_file`, `results[]` with `rank`/`path`/`line`/`line_end`/
  `legs`/`cosine`/`bm25`/`rrf`, `match` at `--detail snippet`, `body` at
  `--detail full`), plus top-level `mode` (`"static+rerank"` |
  `"static-only"`), `judge` (the artifact identity of the model that ordered
  the results — `null` when no rerank ran), **`locator` (`"pick"` /
  `"maxsim-rrf"` / `null`)** naming the window locator that touched the order,
  `est_seconds` (recomputed after
  backend selection, so it matches the work actually done — a stub rerank
  backend excludes the rerank term), and a per-hit `cosine_source`
  (`"rerank"` = an hs1 logit | `"rerank_cosine"` = an embedder's cosine |
  `"static"` = potion) naming which model produced `cosine` — the same key
  swaps model between modes, and these fields keep a model swap from reading
  as a relevance delta. **`cosine` is a logit under `hs1` and a cosine under
  `embedder`/`static`: only the ORDER is comparable across judges, never the
  value.** `line`/`line_end` are REAL source line
  numbers from the chunker. `match` is a term locator (`synthetic: false`)
  ONLY when the lexical leg actually found the hit's chunk; every
  rerank- or static-scored hit reports a preview (`synthetic: true`) —
  a slice cannot locate a token at line granularity, so precision is
  never overclaimed. `match.locator` is the three-state version of that
  flag (`"term"` | `"occurrence"` | `"preview"`, with `synthetic` derived as
  `locator == "preview"`); for `quick` the middle state is the interesting one:
  a rerank/static hit whose chunk BODY contains a query token reports
  `"occurrence"` with the real line, where it used to be forced to a preview
  because the token scan ran over the whitespace-joined slice. The token is not
  why the hit ranked — only that it occurs there — which is exactly why that
  state is not called `"term"`. `match.quote` / `match.quote_truncated` carry
  the same
  additive contract as `search`: the verbatim complete source line (capped at
  200 chars, prefix-only, never reflowed) or `null` when the snippet is a
  preview with no honest line to point at. The `rrf` field is emitted for
  parser parity but does
  NOT explain quick's ordering (output order is the deciding leg's score).
- `--per-file N` (**default 1**, `0` disables): STRICT per-path cap. At most
  N chunks per distinct path; later chunks of a repeated path are **dropped**,
  not backfilled, so the top-k is distinct answers. This differs from
  `egr search --per-file` (default 3), which backfills the overflow so recall
  never drops — correct there, where `k` rows are promised from a known index,
  but wrong for `quick`, which ranks a never-seen tree and would spend a slot
  on a second chunk of a file already in the list (measured: 71 of 1123 CoREB
  queries had one doc at two ranks inside a single top-10). Top-level
  `suppressed_same_file` counts the dropped rows; `files` counts distinct
  paths in the output.
- **Budget gate (time)**: a pass-1 census (stat + count only, NOTHING
  retained) projects the run and aborts the walk the moment the projection
  exceeds `--budget` (default 10 s) → exit 1, JSON error with three hints:
  narrow the path / `egr index` once then `search` / raise `--budget`.
  **Never subsamples** — a recall lie. The projection counts chunks at the
  chunk cap the run will actually use — `chunker::chunk_max_chars()`, i.e. the
  `--chunk-max-chars` / `EGR_CHUNK_MAX_CHARS` value, not the 2000-char default —
  so a lowered cap raises both the projected chunk count and `est_seconds` by
  the ratio of the caps (4× at a 500-char cap). Projecting with the constant
  made the gate under-fire and `est_seconds` under-report by that factor.
- **Memory guard (`--max-bytes`, default 64 MB)**: independent of the time
  budget — time and RAM are different failure modes. The same pass-1 census
  refuses before a single body is read. The memory model, measured and
  regression-tested:
  - pass 1 (walk/census): **O(1)** memory — file bodies never retained;
  - pass 2: the retained text exists **exactly once** (one contiguous
    arena; chunks are `(offset,len)` into it) — the first implementation
    cloned every body for the tokenizer and OOM'd a 15 GB tree *after* the
    gate, which is why the gate now runs first;
  - peak RSS is **O(retained text + model + vectors)**, bounded by
    `--max-bytes` — ~197 MB on a 2 MB tree (the models, not the text), and
    a 15 GB tree is refused in ~1 s while still walking.
- **All-binary or no-text tree**: exit 1 with counts named
  (`"412 files, 412 binary"`), not exit-0 "no results".
- **`--fast`**: static + BM25 only, no judge (~1.1 s at 2 MB versus ~2 s),
  `mode: "static-only"`, `judge: null`. Quality ceiling: ranking is
  potion-cosine, which is noisier than either judge — fine for a quick-look,
  not for adjudication. `timings_ms` proves the skip: `rerank=0
  judge_load=0 embedder_load=0`, same zero-means-elided contract as
  `--vector-weight 0`.
- Walk behaviour matches `index` exactly (same walker): ignore files,
  explicit-path wins, `--no-ignore`. Skip categories
  (`binary`/`too_big`/`non_utf8`/`failed`) are counted and named in the JSON.
- `timings_ms` uses `search`'s convention (integer ms, `0` = stage did not
  run): `walk`, `static`, `fts`, `rerank`, `judge_load`, `embedder_load`,
  `session_load`, `tokenizer_load`, `daemon`, `via_daemon`, **`locator`**,
  **`judge_pairs`**, `total`.
  `judge_load` is the JUDGE's load cost and `embedder_load` is kept at the
  same value for parser compatibility — for `quick` it has always meant "the
  rerank backend's load", never the index embedder's. `locator` is the
  locator's own cost (0 when `--locator off`), kept separate for the same
  reason. **`judge_pairs` is the count of texts actually sent to the judge**,
  emitted so a run's cost is machine-checkable: `maxsim-rrf` pays a second draw
  on every windowed candidate, and a report that claimed otherwise is why this
  field exists.
- Requires the potion artifact at `models/potion/`: `quick` is the only
  command that loads it (sha256-verified like every backend, SPEC §5).

JSON:
`{"query","k","mode","judge","locator","est_seconds","files","suppressed_same_file","skipped":{"binary","too_big","non_utf8","failed"},"results":[{"rank","path","line","line_end","legs":{"vector","lexical","lexical_state"},"cosine","cosine_source","bm25","bm25_state","rrf","match"?|"body"?}],"timings_ms":{…}}`

**`legs.lexical_state` / `bm25_state`** (`"ran"` | `"skipped"` |
`"empty_query"`, always present, one value per hit) say whether the transient
BM25 leg actually looked, because `legs.lexical: null` and `bm25: null` alone
cannot: `null` means any of three different things.

| state | `legs.lexical` / `bm25` | means |
|---|---|---|
| `"ran"` | a rank/score, or `null` | the leg was built and the MATCH was non-empty. `null` here is a **genuine miss**. |
| `"skipped"` | `null` | `plan.bm25_quota == 0` (the NL route, `QUOTA_NL`): the leg never looked, so `null` says nothing about whether a lexical match exists. |
| `"empty_query"` | `null` | the leg was built but `store::fts_query` produced an empty MATCH — the query has no word characters (e.g. `::`). Consulted, nothing to look for. |

So `"ran"` is about the leg **running**, not about it finding anything: a
`null` beside `"ran"` is a real miss and the only state where that inference
is sound. A query with no word characters *and* no separator (`+++`) routes NL
and therefore reports `"skipped"`, not `"empty_query"`. These two fields are
purely additive reporting: order, `cosine` and every score are unchanged by
their presence.

Measured on `probe/corpus` (6 cores, 42 files; median of 50 queries, hs1
judge; the load/scoring split below is the 2026-11-24 **in-process** figure, a
path removed on 2026-11-26 — `quick` now scores through a daemon or a one-shot
child, and those numbers are in the `egr serve` section): walk 10 ms, static 88 ms,
fts 1 ms, **judge load 845 ms**, judge scoring ~851 ms → **total ~1.8 s**, **peak
RSS ~568 MB** (median; max 595). With `--judge embedder` on the same box: judge load 472 ms, scoring
1434 ms, total ~2.0 s, peak ~530 MB. `--fast` is ~0.1 s + potion load.
Peak RSS stays O(retained text + model), bounded by `--max-bytes` rather than
tree size — but note the hs1 session is the dominant term (~450 MB marginal,
the split-mmapped weights plus ORT state), so `quick` with hs1 is a ~0.6 GB
process, not a ~0.2 GB one.

### `egr status`

No model load; ~2 ms. JSON: `{"root","indexed",…,"model","dim","chunks","paths","vectors","vectors_mismatch","daemon"}`.
`vectors` is `consistent | inconsistent | missing`. The verdict compares the
row count **and the dim**: a `vectors.bin` written at a different width is
`inconsistent` even when the counts agree (every cosine would be wrong).
`vectors_mismatch` is a human reason (`"vector dim 256 != model dim 320"`) or
`null` when consistent.

`daemon` is always present and is never an error:

```json
{"running":true,"pid":4021,"uptime_s":17,"rss_mb":232,"requests_served":3,"vram_mb":860,"vram_peak_mb":1240,"socket":"/run/user/1000/egr/daemon.sock","residents":[…]}
{"running":false,"pid":null,"uptime_s":null,"rss_mb":null,"socket":"/run/user/1000/egr/daemon.sock"}
```

The socket path is reported even when nothing is listening — it is where a
daemon *would* be, which is the string an agent needs to debug "why is this
slow". `rss_mb` is 0 on a platform without `/proc/self/status` (unknown, not a
number invented).

`vram_mb` is MiB the daemon holds on the card **right now**, read from its own
`/proc/<pid>/fdinfo` and folded per device (`drm-total-vram` first, then the
legacy `drm-memory-vram`; every fd of one `drm-pdev` counted once at its max), so
two render fds of one card cannot double it. `vram_peak_mb` is that process's
high-water mark, sampled every 250 ms. **0 and `null` are different answers**: 0
is a daemon that opened no GPU (a stub, or ort with no card), `null` is a `/proc`
that could not be read. Measured on this box with hs1 on Vulkan:
`vram_mb: 860`, `vram_peak_mb: 1240` (the load transient), `rss_mb: 268`.
`egr status` on an unindexed root reports the same `daemon`
object alongside `indexed:false`.

### `egr status --check`

Staleness report (SPEC §9.11): compares each indexed file's stored `(mtime,
size)` against the live tree and reports `fresh` / `changed` / `deleted` /
`unknown` counts. A read never creates state (constraint 7): `--check` on an
unindexed root reports `indexed:false` and writes nothing. JSON adds a `stale`
object: `{"files","fresh","changed","deleted","unknown","paths":[{"path","status"},…]}`
listing only the non-fresh files.

### `egr status --fleet`

The one-glance fleet answer (SPEC §7.0, fleet observability): lists EVERY
daemon across BOTH default socket dirs — `$XDG_RUNTIME_DIR/egr/` **and**
`/tmp/egr-<uid>/` (a daemon lives in whichever its parent process resolved)
— with path, model, pid, uptime, RSS and requests served. Same ~2 ms, no
model load: it is the same `stats` control op the per-root status uses.

```bash
$ egr status --fleet
daemon: /run/user/1000/egr/daemon.sock (pid 4021, uptime 432s, rss 232 MB, 117 requests, 2 resident)
```

JSON: `{"fleet":[{"running":true,"pid":4021,"uptime_s":432,"rss_mb":232,"requests_served":117,"vram_mb":0,"vram_peak_mb":0,"socket":"…","residents":[{"model":"f2llm-80m","kind":"embedder","model_id":"…","runtime":"ort","idle_s":0}, …]}, …]}`

There is **no daemon-level `model_id`** in this object, and that is deliberate:
one daemon holds a *set* of models, so a single id could only name one of them
and would be wrong for the rest. `residents` is the answer to "what is in
there", and it is the same field `status` reports.

Zero daemons: exit 0 — human `no daemons running`, JSON `{"fleet":[]}`.
Absence is an answer, not an error.

Nodes that exist but do not answer are reported as `not answering (left`
`alone)` (JSON: a `null` entry) — never unlinked: a refused node may be a
daemon between `bind()` and `listen()` (the start-grace race), and `status`
is a read. `serve --stop --all` skips them too, by name.

**Honest limitation:** daemons started with `serve --socket PATH` outside
the default dirs are NOT listed — a filesystem-wide scan would be slow and
permission-noisy. Probe one of those with a plain `egr status` and
`EGR_SOCKET=<path>`.

### `egr drop <PATH> | --all`

Neither or both → error (destructive intent must be unambiguous). Never embeds;
rewrites the vector file from the DB.

JSON: `{"dropped","paths"}` or `{"dropped","scope":"all"}`.

### `egr verify <PATH:LINE> --quote "…"`

Checks a citation against live bytes: reads the file, locates the quote in its
bytes and says where it is. No model, no index write — `~3 ms` on a small file
most of which is process start (measured: 20 runs in 61 ms on this box).

JSON: `{"found","byte_offset","line","crlf","stale"}`. `byte_offset` is a BYTE
offset into the file as it is now; `line` is where the quote actually starts
(not the line you asked for), `null` when not found. `crlf` is a fact about the
file, not the quote: a citation taken from a CRLF file and re-checked against an
LF one is a real difference and every line after the first has shifted.

- `found:false` + `stale:"deleted"` when the file is gone — **a verification
  answer, exit 0**, not a command failure. Only an unreadable file (EACCES, EIO)
  is an error, because it says nothing about the citation.
- a citation line past EOF is reported (`found:false`) with a stderr note naming
the file's line count; a citation that is not `PATH:LINE` is a usage error
(exit 2).
- `stale` reuses the per-hit vocabulary (`fresh`/`changed`/`deleted`/`unknown`,
  see `src/freshness.rs`) and is `unknown` when the root has no index — the file
  is still verified against its bytes either way.

## Error contract (the part that matters for agents)

With `--json`, **every** failure — including bad argv and flag validation —
prints exactly one object on **stdout** and exits nonzero:

```json
{"error":{"message":"not indexed: /x — run `egr index <path>` first","hint":"run `egr index <path>` for that root first"}}
```

- exit `1` = command failure, exit `2` = usage error. The usage class covers
  both a rejected flag **name** (unknown flag, missing subcommand — clap) and
  a rejected flag **value** (`--embedder bogus`, `--threads 0`,
  `--detail zzz` — the value validators): one class, one code, so an agent
  branching on "exit 2 = my invocation was malformed, fix and retry" sees the
  same code whichever layer caught the mistake. (Value errors exited 1
  before v0.7.1 — the misroute this rule exists to prevent.)
- `message` is the full developer-facing reason (includes the anyhow cause chain).
- `hint` is the actionable next step, stable across commands.
- stderr still carries the human rendering; nothing is written to stdout on
  success other than the documented object.

Why: an agent that pipes stdout (`egr … --json 2>/dev/null`) previously got an
empty stream plus exit 1 and could only guess. Silent failure is worse than a
loud one.

## Measured behaviour (f2llm-80m-q8, i5-12400F, 6 threads)

Numbers below are from `timings_ms` on this machine, not projections. Reproduce
with `egr search … --json | jq .timings_ms` in the root named.

| operation | time |
|---|---|
| `status` | 2 ms |
| `search` `/tmp/opencode/coldwarm`, 128 chunks, cold process | `embedder_load` 496 ms (`session_load` 271 + `tokenizer_load` 225), `query_embed` 5 ms, `vector_scan` 0, `lexical` 0, `resolve` 0, `total` 502 ms |
| same query, `--vector-weight 0` (lexical only) | `total` 0–15 ms, every vector stage exactly 0 |
| same query, `--lexical-weight 0` (vector only) | `total` ~570 ms, `lexical` exactly 0 |
| `index` on the same warm root | `walk` 0–1 ms, `embed` 0, `vectors` 6–9 ms, `embedder_load` ~500 ms, `total` ~510 ms |
| `index` 100 fresh chunks (20 files) | `walk` 4 ms, `embed` 7594 ms, `vectors` 7 ms, `embedder_load` 492 ms, `total` 8103 ms |
| `index` 1080 chunks, stub backend | `walk` 69 ms, `embed` 15 ms, `vectors` 77 ms, `total` 166 ms |

The load dominates a cold search and **cannot** be folded into the query cost:
`embedder_load` and `query_embed` are separate keys precisely so a claim like
"the query takes 3 ms" can be checked against the ~500 ms that precedes it. On a
fresh index the walk is negligible next to inference (4 ms vs 7.6 s for 100
chunks); quantization is single-digit milliseconds. Anything that does not add
up to `total` is model load, store open, the `--force` wipe or process teardown
— each named or left in the residual, never hidden inside a stage.

The previously documented "530 ms cold, of which 274 ms session + 220 ms
tokenizer" came from a one-off hand probe. The measured split on this machine is
`session_load` ~270–315 ms and `tokenizer_load` ~225–263 ms, i.e. load ≈ 500–580
ms and cold `total` ≈ 500–590 ms. Use `timings_ms` for current numbers instead
of this table, which ages with the artifact cache and the CPU's thermal state.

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

# where did the time go? (and prove a leg was skipped)
egr search "q" --json | jq .timings_ms
egr search "q" --json --vector-weight 0 | jq '.timings_ms | {embedder_load, query_embed, vector_scan}'
```

## `egr serve` protocol reference (v1)

For a non-Rust client (a script, another language's tool, a test harness). One
request per connection. The response is read from the same connection, then the
client closes.

```
frame := u32_be(len) || utf8 json      len <= 64 MiB
```

Requests:

```json
{"v":1,"op":"embed","kind":"query"|"document","texts":["…"],"model_id":"…"}
{"v":1,"op":"ping"}
{"v":1,"op":"stats"}
{"v":1,"op":"shutdown"}
```

`v` is optional for forward compatibility but a present-but-different value is
refused (a mismatched client must not be answered by guess). `texts` is capped
at 1024 entries. `kind` is validated (`query`/`document`) and carried for
diagnostics only: **the client applies the ceremony**, so the daemon never
changes a vector based on it. `model_id`, when present, must equal the daemon's
or the request is refused rather than answered.

Responses:

```json
{"vectors":[[0.1,-0.2,…]],"dim":320,"truncated":0}
{"version":"0.5.3","model_id":"…","pid":4021,"uptime_s":17,"dim":320}
{"pid":4021,"uptime_s":17,"rss_mb":232,"requests_served":3,"model_id":"…","vram_mb":860,"vram_peak_mb":1240}
{"ok":true}
{"error":{"message":"…","hint":"…"}}
```

A client that gets `error`, a closed connection, or no answer within its timeout
should run in-process (that is what the shipped client does).
