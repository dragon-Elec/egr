# T7 — `index --dry-run`

Status: **shipped**. `egr index <PATH> --dry-run` reports what a real run would
embed, and writes nothing at all — no store, no vectors, no `<root>/egr/`, no
model load.

## What it does

`--dry-run` runs the *same* pipeline a real `index` runs up to the point where
the first write would happen:

| stage | real run | `--dry-run` |
|---|---|---|
| walk (`collect_files`, ignore rules) | yes | yes — same function, same rules |
| per-file filter (size / NUL sniff / UTF-8) | yes | yes — same function (`index::indexable`) |
| chunk (`chunker::chunk`, global max-chars) | yes | yes |
| incremental skip (size+mtime+hash+ceremony digest) | `Store::open` | `Store::open_existing` (read-only) |
| model load, embedding, vectors.bin, prune | yes | **no** |

The filter was extracted out of the real loop into `index::indexable()` for this
reason: a second copy of a four-branch filter is a promise to drift, and a dry
run that promises chunks the real run skips is worse than no dry run.

## Measured

Environment: stub embedder (`EGR_EMBEDDER=stub`, 256-d), `EGR_NO_DAEMON=1`, so
the comparison is about counting, not inference. Full numbers, `--json`:

| tree | dry `files_seen` / `chunks` / `bytes` | real `files_seen` / `chunks` | match |
|---|---|---|---|
| `probe/corpus` (copy) | 42 / 50 / 28,901 | 42 / 50 | exact |
| `src/` (copy, 88 files, 1.4 MB) | 88 / 760 / 1,416,484 | 88 / 760 | exact |

The second row is the stronger check: the real run reported `cache_misses: 760`
— every chunk went to the model — so the dry run's `chunks` equals the number of
embeddings a real run performs, not merely the number of rows it ends with.

Warm tree (same `probe/corpus` copy after a real `index`):

```
dry run: 0 of 42 files would be embedded | 0 chunks (0 KB) | 50 cached | ~0.0s | model=stub-256 | nothing written
```

`files_unchanged: 42`, `chunks: 0`, `cached_vectors: 50`. That is the honest
shape: the run would embed **nothing** and pay for nothing, and the asked-for
denominator ("of 42") is the indexable set, not the file count.

Zero-write proof: `test -e <root>/egr` is `NO` after a dry run on `/tmp` copies,
on `probe/corpus`, and on `src/` inside the repo. The only thing a dry run opens
is an existing `index.db`, and only for reading.

Cost: **4 ms** walk+filter+chunk for 88 files / 1.4 MB (`timings_ms.walk`), 0-2 ms
on `probe/corpus`. A dry run is always cheap; the expensive thing it does not do
is load the model.

## Output

Human (stderr, silent under `--quiet`):

```
dry run: 42 of 42 files would be embedded | 50 chunks (28 KB) | 0 cached | ~0.1s | model=stub-256 | nothing written
```

JSON (stdout, one object, exit 0):

```json
{"dry_run":true,"wrote":false,"root":"…","target":"…","model":"…",
 "files_seen":42,"files_would_update":42,"files_unchanged":0,
 "chunks":50,"bytes":28901,"cached_vectors":0,"est_seconds":0.06,
 "skipped":{"binary":0,"too_big":0,"non_utf8":0,"failed":0},
 "timings_ms":{"walk":0,"total":0}}
```

- `wrote: false` is the contract in one field.
- Every `skipped` key is present at zero (the stable-key rule `index --json`
  already follows).
- `cached_vectors` counts stored embeddings for this model (rows in
  `chunk_vectors`); `0` on a root with no index, because there is no database to
  ask.
- `est_seconds` is the **shipped throughput model** — `quick`'s
  `route::projected_seconds` (static leg 880 chunks/s + the walk term) — not a
  measurement of this machine's embedder. On the 88-file tree it predicts
  0.87 s for 760 chunks.
- `--force --dry-run` is a **usage error** (exit 2, both modes): `--force`
  exists to wipe and a dry run writes nothing, so the pair has no meaning and
  guessing one would teach the caller that a dry run validated their wipe
  (constraint 8).

## What it deliberately does not predict

- **Tokenisation losses.** `--allow-truncation` accounting needs the tokenizer,
  i.e. the model. A dry run loads none.
- **Per-batch throughput / daemon latency.** The estimate is a throughput model,
  labelled as one. A real run's `timings_ms.embed` is the truth.
- **Vector-file rewrite cost** (`finish_vectors_file`), which is O(index), not
  O(change).

## Verification

- Unit test `commands::index_dry::tests::dry_run_writes_nothing_and_matches_a_real_index`
  (guarded by `testlock::env()`, `EGR_EMBEDDER=stub`): asserts no `<root>/egr/`
  after the dry run, that the NUL-containing file is *counted* as binary (not
  silently absent), then runs the real `cmd_index` and asserts
  `store.count() ==` the dry-run chunk count. **passes**.
- Full suite under `bench/tools/sentinel.py` on the final source:
  `264 passed; 0 failed; 3 ignored` in 68.6 s plus the integration binaries
  (`2+2+4+10+13+3 = 34`), sentinel exited 0, **0 build warnings**.
- Live checks above (`probe/corpus`, `src/`) were run on the release binary, not
  only in tests, and `git status` shows no `egr/` inside any checked-in tree.

## Files

- `src/commands/index_dry.rs` (new, 7.7 KB) — the command, its JSON, its test.
- `src/commands/index.rs` — `--dry-run` branch before `backend::select`, plus the
  extracted `indexable()` shared by both paths.
- `src/store/mod.rs` — `Store::cached_vectors(model_id, dim)`.
- `src/cli.rs`, `src/main.rs` — the flag, its plumbing, the `--force` conflict.
- `CLI.md` — `index --dry-run` section and its JSON shape.
