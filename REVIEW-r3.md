# egr — round 3: verification of `0d29f41` + new findings

Reviewer: Saffron · 2026-11-09
Subject: commit `0d29f41` (EGR2, error-contract pass) — verified against SPEC v0.1
Method: full re-read of all five files (1,234 lines) + black-box re-probe of every r2 finding
plus new probes aimed at the code the fix commit introduced.

Companion to `REVIEW.md` (r1) and `REVIEW-r2.md` (r2). This pass does not repeat what those
established; it confirms them and adds what reading the *new* code turned up.

---

## Status of r2's findings

| ID | Claim | Verdict |
|---|---|---|
| R1 | skip drops blake3 | **CONFIRMED** — stale text served |
| R3 | >32MB double-counted | **CONFIRMED** — "2 >32MB" for one file |
| R4 | LIKE wildcard in `--path` | **CONFIRMED** — `a_b` matches `axb` |
| R5 | `drop` fails on vanished path | **CONFIRMED** — unremovable |
| R8 | `-k` short flag missing | **CONFIRMED** |
| R2 | over-broad `egr` exclusion | **CONFIRMED, and worse than r2 said** — see S1 |
| R7 | embedder hardcoded ×4 | unchanged, still four call sites |

Build: 9 tests pass, 1 warning. The three r1 blockers are genuinely fixed — I re-ran the exact
r1 reproductions and signed decode, sparse rowids, and truncation handling all behave. The EGR2
in-file rowid map is a better design than the sidecar I proposed. That part of the fix commit is
good work and should not be re-litigated.

What follows is what the fix commit broke or left.

---

## New findings

### S1. `egr` cannot index a directory named `egr` — including its own repo

This is R2 at its worst, and it deserves its own entry because the failure is total and silent.

`is_noise_dir` (main.rs:96) rejects any path with an `egr` component. `collect_files` uses it in
`filter_entry`, so every child of a root named `egr` is rejected at the walk:

```
$ cd /media/ray/data/maintainance/basic-RE/egr     # this repo
$ egr index .
indexed: 0 of 0 files | no skips | 0 chunks | 0.0s | model=stub-256
```

`0 of 0 files | no skips` is a **clean success message for total failure**. The tool reports that
there was nothing to do, when in fact it refused to look. §2.5 says "no silent successes"; this is
a silent success that is also a silent total failure.

The same happens for any user directory named `egr` — which, for a tool called `egr`, is not a
hypothetical. Anyone who clones this repo and runs `egr index .` gets an empty index and no
diagnostic.

Fix: the index's own directory is already excluded correctly by `files.retain` against
`root.join("egr")` and by the walk root. Delete the `egr` arm from `is_noise_dir` entirely, keep
`.git` and `target`, and exclude the index dir by exact prefix comparison instead of by component
name. Then add a test: index a tree whose root basename is `egr`.

### S2. `--path x` matches `xyz` — scope leak in both legs

Distinct from R4's wildcard problem, and it survives fixing R4. `ids_under_prefix` builds
`LIKE '{prefix}%'` with no path separator:

```
dirs: x/ and xyz/, both containing "needle"
$ egr search needle --path x
 1. 0.033 .../xyz/out.txt:1      <-- outside the requested scope
 2. 0.032 .../x/in.txt:1
```

Escaping `_` and `%` (the R4 fix) does not help: `x%` still matches `xyz`. The prefix must be
`{prefix}/` (or `{prefix}` exact for a file), not `{prefix}`. Same bug in `prune_missing_under`:
indexing `x` pruned a row under `xyz` in my probe.

This is the third iteration of the same defect — r1 filtered one leg, r2 filtered both legs with a
wildcard hole, now the prefix boundary is wrong. The lesson is that `LIKE` on a path string is
the wrong primitive. Store a `dir` column (the canonical parent directory) and match
`dir = ?1 OR dir LIKE ?1 || '/%'`, or compare `Path::starts_with` in Rust after fetching
candidates. Either is correct by construction; string concatenation into `LIKE` is not.

### S3. `--path` starves the fusion stage: a real query returns "no results"

`cmd_search` fetches `k*4` candidates from each leg **globally**, then filters by scope
(main.rs:281–300). When out-of-scope matches outnumber the candidate budget, the in-scope result
never enters the list:

```
300 files in noise/ matching "needle", 1 file in target_dir/ matching "needle"
$ egr search needle --path target_dir
no results
$ egr search needle --path target_dir --k 100
 1. 0.033 .../target_dir/want.txt:1
```

A scoped search reports nothing while the answer exists, and the only workaround is to raise `k`
until the budget happens to be big enough. For an agent this is indistinguishable from "the file
is not there".

Fix: apply the scope predicate **inside** both legs, not after them. For FTS that means the
`WHERE` clause (with S2's prefix fix); for the vector leg, either filter during the scan or
over-fetch adaptively until `k` in-scope hits are found or the index is exhausted.

### S4. The rebuild holds the entire corpus in RAM three times over

main.rs:222–228:

```rust
let bodies: Vec<(i64, String)> = st.all_chunk_bodies()?;   // all chunk text
let mut texts: Vec<String> = bodies.iter().map(|(_, b)| b.clone()).collect();  // all text AGAIN
let vecs = emb.embed_batch(&texts)?;                        // all f32 vectors
```

At the spec's own target — 1M chunks, 256 dim — `vecs` alone is 1M × 256 × 4 B ≈ **976 MB**, on
top of two copies of the chunk text. The design target is an 8 GB DDR3 laptop (§1.3). §2.2 says
"the kernel page cache is the only in-memory copy of vectors"; this path holds a full fp32 copy in
the heap before quantizing, which is the exact multi-GB RSS failure mode §2.1 exists to prevent.

The irony is that the *search* path honors the constraint beautifully (mmap, no resident copy) and
the *index* path violates it. Since indexing is the operation that runs on the big corpus, this is
the wrong way round.

Fix: stream. Read chunk bodies in pages (`LIMIT/OFFSET` or a rowid cursor), embed in batches of
32–64, quantize each batch, and append to the output file. The scales are the only thing that
needs a full pass first — and they can be computed in a first streaming pass, or accumulated
online and the file rewritten once (still streaming, still bounded).

Also: `embed_batch(&texts)` passes the whole corpus as **one** batch. With the stub that is fine;
with a 314 MB ONNX model it is an unbounded batch size and an OOM. Batch size must be a constant,
not "however many chunks exist".

### S5. `new_chunks` is dead — every chunk is cloned for nothing

main.rs:164, 211–213:

```rust
let mut new_chunks: Vec<store::ChunkRow> = Vec::new();
...
for r in &rows { new_chunks.push(r.clone()); }
```

`new_chunks` is never read. It was the r1-era accumulator, superseded by `replace_file`, and left
behind. Every chunk body is cloned into it and dropped. Delete it. (`grep -n new_chunks` returns
only the declaration and the push.)

### S6. `over_count` is dead, and it is the tell for R3

main.rs:151 `let over_count = stats.too_big;` and main.rs:172 `let _ = over_count;`. The
pre-count pass at :142–150 was meant to be a separate number, the variable was orphaned, and the
main loop counts the same files again. Delete the pre-pass (:142–150) and both `over_count` lines;
the main loop already checks the cap before reading, which is what §12.1 asks for.

### S7. `drop <path>` re-embeds the entire corpus to remove one file

main.rs:369–374: after deleting one path, `cmd_drop` calls `all_chunk_bodies()` and re-embeds
everything. With the stub this is invisible; with the real model, removing one file costs a full
corpus re-embed. The EGR2 rowid map makes this unnecessary — you can rewrite the vector file by
copying rows forward and dropping the dead ones, with no model call at all.

This is worth fixing before milestone 2, because "drop one file" is a common operation and it
currently has the same cost as "rebuild the world".

### S8. `--path` requires the target to exist; `--root` and `--path` resolve against different bases

`canonical(Path::new(p))` (main.rs:270) fails if the path is gone:

```
$ egr search alpha --path nosuchdir
Error: path not accessible: nosuchdir
```

Scoping a search to a directory that was just deleted is a reasonable thing to want (it should
return nothing, not an error). Same class as R5.

Separately: `--root` is a global flag but `--path` canonicalizes against the **process CWD**, not
against `--root`. Running from a subdirectory with `--root ..` scopes `--path` to the wrong tree.
Pick one base and document it.

### S9. `search`'s consistency check catches count drift but not rowid drift

main.rs:257 compares `vec_meta.count` to `db_count`. That catches a missing or truncated file. It
does not catch the case where the counts agree but the rowid map points at deleted ids — which is
precisely the failure `resolve` then reports as `chunk N vanished from DB`. Cheap improvement:
have `validate()` also assert the rowids are strictly ascending and all `> 0`, and have `status`
report the max/min rowid against the DB's. Not urgent; the error message is already honest.

### S10. `drop_all` is still two unwrapped DELETEs

store.rs:190–195: `DELETE FROM chunks` then `DELETE FROM chunks_fts`, no transaction. A crash
between them leaves chunks empty and FTS populated — the drift EGR2 was designed to prevent on the
vector side, still present on the DB side. Wrap in one transaction, add
`PRAGMA wal_checkpoint(TRUNCATE)`. (Carried from r2's R6; still open.)

---

## On the spec, again

The spec has now fallen two commits behind the code. §12.3 asks the reviewer to check the byte
layout against §3, and that check **fails** — not because the code is wrong but because §3 still
describes EGR1 with no rowid map. A spec that describes a previous version of the code is worse
than no spec, because it makes the audit checklist produce false findings.

Concretely, before the next review pass:

1. **§3** — rewrite for EGR2: magic `EGR2`, `rowids: count * i64` between scales and rows.
2. **§7** — `(path,size,mtime,blake3)` is not what the code does (R1). Either implement the hash or
   change the tuple to `(path,size,mtime)` and state the tradeoff.
3. **§7** — `[-k N]` is not the flag; it is `--k N` (R8).
4. **§9.3** — "`search --path` is SQL `LIKE '%…%'` — substring, not glob" is now wrong twice: the
   code uses `LIKE 'prefix%'`, and that prefix is both wildcard-vulnerable (R4) and
   separator-unaware (S2). Rewrite the gap to describe what is actually true.
5. **§9** — add: `drop` cannot remove a vanished path (R5); `index` does not hash contents for the
   skip decision (R1); `--path` scope is applied after the candidate limit (S3).
6. **§2.2** — the constraint is honored on the read path and violated on the write path (S4). Say
   which one the constraint is about, or fix the write path.

---

## Priority

1. **S4** — the RAM shape of the rebuild. This is the one that makes the tool unusable on the
   hardware the spec names, and it gets worse with a real model. It is also the hardest, so start
   it first.
2. **R1** — same-size edits serve stale text. A search tool that confidently returns yesterday's
   content is worse than one that re-indexes too often.
3. **S2 + S3** — `--path` is broken in two independent ways and it is the scoping primitive agents
   will lean on. Fix the prefix boundary and move the filter inside the legs.
4. **S1** — delete the `egr` component check. One line, and it currently makes the tool unable to
   index its own repository.
5. **R4** — escape or abandon `LIKE`.
6. **R5, S8** — make `drop` and `--path` work on paths that no longer exist.
7. **S5, S6, S10** — dead code and the missing transaction. Small, do them in the same commit.
8. **S7** — drop without re-embedding, before milestone 2.
9. **R7** — `build_embedder()` before milestone 2, not after.

---

## The honest summary

The r1 blockers are fixed properly and the EGR2 format is a genuine improvement on what I
suggested. The error contract is real, the tests test the right things, and the search path is
now well-behaved.

The pattern in what is left is different from r1. r1's bugs were "the code does not do what the
spec says". These are "the code does what it says at the point of the fix and not one step
further": `--path` got a scope filter and inherited a prefix-boundary bug; the skip check got a
multi-chunk fix and lost the hash; the telemetry got skip counters and double-counts; the rebuild
got batched and lost its memory bound.

That is normal for a fast fix commit, and it is why this pass exists. But two of these are not
cosmetic: **S4** violates the constraint the whole architecture is built around, and **S1** means
the tool cannot index the directory it lives in. Those two I would not ship.
