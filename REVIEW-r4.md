# egr — round 4: verification of `606fe3b`

Reviewer: Saffron · 2026-11-09
Subject: commit `606fe3b` ("fix(r3): S1-S10 + R4/R5") on top of `0d29f41`
Method: full diff read + black-box re-probe of every claim, plus adversarial probes on the
specific edges the implementer asked about.

Companion to `REVIEW.md` (r1), `REVIEW-r2.md` (r2), `REVIEW-r3.md` (r3).

---

## Scoreboard

| ID | Claim | Verdict |
|---|---|---|
| S1 | `egr` dirs indexable; index dir excluded by exact prefix | **FIXED** — verified |
| S2 | separator-aware escaped path scoping | **FIXED** — verified incl. `%`, `_`, `~` |
| R4 | LIKE wildcard injection | **FIXED** — verified |
| S3 | scope inside both legs, no k\*4 starvation | **FIXED for correctness** — but see T3 |
| S4 | streaming two-pass rebuild, batch ≤ 64 | **FIXED** — verified, 11 MB RSS at 4000 chunks |
| S5/S6 | dead code removed | **FIXED** — `new_chunks`/`over_count` gone |
| S7 | drop rewrites vectors without re-embedding | **FIXED** — verified byte-exact |
| S8 | `--path` on vanished path warns + empty | **FIXED** — verified |
| R5 | drop works on vanished path | **PARTIAL** — absolute works, relative does not (T4) |
| S10 | `drop_all` single transaction + checkpoint | **FIXED** — verified |

Tests: 11 pass. Build: 2 warnings (`all_chunk_bodies` dead, one needless `mut`).

This is the strongest commit in the series. The three things I asked to break — S2/S3 scoping with
weird paths, streaming-rebuild byte identity, drop-doesn't-reembed — I could not break. Details
below, then the new findings.

---

## What I verified and could not break

**S2/R4 — scoping is genuinely correct now.** Probed with literal `_`, `%`, and `~` in directory
names, each paired with a decoy that a naive `LIKE` would match (`a_b` vs `axb`, `p%q` vs `pXq`,
`t~u` vs `tXu`). Every case returned only the requested directory. The `escape_like` +
`ESCAPE '~'` + `'/%'` suffix combination is right, and it is applied consistently in
`ids_under_scope`, `prune_missing_under`, and `match_indexed_paths` — one canonical helper, which
is what I asked for. `--path` on a file (not a directory) also works, via the `path = ?1` arm.

**S3 — starvation is gone.** The 300-noise repro now finds `target_dir/want.txt` at default k.
`k=1` with in-scope ties is deterministic across 5 runs (rowid tie-break holds).

**S4 — the byte-identity claim survives a real corpus.** I did not trust the unit test's synthetic
rows, so I indexed 150 real files, copied `vectors.bin`, forced a full rebuild, and `cmp`'d:
identical. Peak RSS on a 2000-file / 4000-chunk corpus: **11 MB**. That is the constraint honored
for real, not just in the test.

On the tradeoff question — two embed passes vs holding int8 pages and patching scales post-hoc —
**the two-pass choice is correct and I would not change it.** The alternative requires either
(a) a second file rewrite pass anyway, or (b) buffering int8 pages, which reintroduces
corpus-sized state in the one place you just removed it. Two passes costs 2× embed time, and embed
time is the thing milestone 2 will optimize with batching and a real model; RSS is the thing that
cannot be optimized away on an 8 GB DDR3 laptop. Pay the time, keep the memory. The only
refinement I would suggest: pass 1 discards the vectors it computes, so with a real model you pay
full inference twice. If that becomes the dominant cost, cache pass-1 output as int8 with
provisional scales and re-quantize in pass 2 — but that is a milestone-2 optimization, not a
correctness issue, and it should be measured before it is built.

**S7 — drop is genuinely model-free and byte-exact.** Timed: index of 801 chunks took 0.28 s,
`drop` took 0.00 s. Verified at the byte level that surviving rows and all scales are identical
before and after (`scales byte-identical: True`, per-rowid bytes identical). Searches on the
survivors still rank correctly. This is the right design — the EGR2 rowid map makes the vector
file derivable from the DB, and you used it.

**S10 — no drift.** After `drop --all`: `chunks: 0`, `fts: 0`, no WAL sidecars. Structurally
closed.

---

## New findings

### T1. `egr/index.db` and `egr/vectors.bin` are committed to git, and contain foreign paths

`git ls-files egr/` returns both files. `.gitignore` contains only `/target`.

The committed `index.db` contains **304 distinct paths, none of them from this repository** — all
304 are from `/tmp/opencode/egr-smoke/`, the implementer's smoke-test tree:

```
/tmp/opencode/egr-smoke/egr-sub/file.txt
/tmp/opencode/egr-smoke/n1.txt
...
/tmp/opencode/egr-smoke/xyz/out.txt
```

This is a real problem for three reasons, in ascending order of severity:

1. **It is index state in version control.** Every `index` run in the repo dirties the working
   tree with a binary diff. `git status` is permanently noisy, and two developers indexing the
   same repo will conflict on a SQLite file.
2. **It leaks the implementer's filesystem layout** into the published repo — absolute paths,
   test-tree names, whatever was in those files. For a tool about to be published to crates.io,
   that is an information-disclosure bug, not just untidiness.
3. **It makes S1's own smoke test misleading.** Running `egr index .` in this repo now reports
   `14 of 16 files | 360 chunks` and `360 chunks across 318 paths` — because the pre-existing
   committed DB still holds 304 foreign rows that `prune_missing_under` cannot remove (they are
   outside the current target's scope). The telemetry line is describing a corpus that is not the
   repo. A fresh clone would show different numbers than the committed state implies.

Fix: `git rm --cached egr/index.db egr/vectors.bin`, add `egr/` to `.gitignore` (the index
directory is by definition derived state), and consider a `git filter-repo` pass before publishing
if the repo is public — the paths are in history either way.

### T2. `is_noise_dir` still drops any user directory named `target`

S1 removed `egr` from the component check but left `target`. Verified: a project with a legitimate
`target/` directory containing `keep.txt` indexes `1 of 1 files` — the file is silently absent, not
counted as skipped, not warned about.

`target` is a Rust build directory and excluding it by default is defensible. But it is excluded
by **component name anywhere in the path**, so `/home/user/target/notes.md` is invisible too. The
same over-reach I flagged for `egr` in r3, now confined to one name. Either move both exclusions
to a root-relative prefix check (`root/target`, not `*/target/*`), or make them configurable, or
document loudly that `target` is reserved. Given the tool's stated purpose ("works on any path"),
silently skipping a directory named `target` anywhere on disk is a surprise.

Note `.git` has the same issue but is far less likely to be a user's content directory, so I would
leave it.

### T3. Scoped search is correct but pays a full scan

S3's fix scans **every row** and filters in memory:

```rust
Some(set) => vi.scan(&qvec, vec_meta.count as usize)?
    .into_iter()
    .filter(|(id, _)| set.contains(id))
    .take(fetch)
```

`vi.scan(.., count)` allocates a `Vec` of `count` scored pairs and runs `select_nth_unstable_by`
over the whole thing, then throws away everything out of scope. At 8001 chunks, scoped and
unscoped both take 0.04 s — indistinguishable at this size, which is why it passes. At the spec's
1M-chunk target it is a 16 MB allocation and a full selection pass **for a query scoped to one
directory**, where the correct answer is a handful of rows.

This is the right correctness trade (never starve the fusion stage), but it is the wrong cost
shape, and it is the same class of problem as r3's S4: correct at the scale you test, wrong at the
scale you claim. The fix is a scope-aware scan — pass the allowed set (or a row bitmap) into
`scan` so it skips out-of-scope rows before scoring them, rather than scoring 1M rows to keep 10.
Cheap version: have `scan` take an optional `&HashSet<i64>` and check membership before the dot
product. That is a few lines and turns the scoped path from O(n) into O(in-scope).

Not urgent for milestone 1. It becomes urgent the moment someone scopes a search on a large index,
which is exactly what an agent will do.

### T4. R5 is only half-fixed: `drop` on a vanished path works only if you pass an absolute path

`cmd_drop` canonicalizes when it can and falls back to the raw string otherwise:

```rust
let qpath = std::fs::canonicalize(Path::new(p))
    .map(|a| a.display().to_string())
    .unwrap_or_else(|_| p.to_string());
```

If the file is gone, `canonicalize` fails, so `qpath` is the **raw argument**. Stored paths are
absolute. So:

```
$ rm a.txt
$ egr drop a.txt          -> Error: not indexed: a.txt        (exit 1)
$ egr drop /abs/path/a.txt -> dropped 1 chunks from 1 path(s)  (exit 0)
$ egr drop ./b.txt        -> Error: not indexed: ./b.txt       (exit 1)
```

The relative form is the one a human types. The fix is to resolve the argument against the index
root when canonicalization fails — `root.join(p)` then canonicalize the parent, or simply try
`root.join(p)` as a second candidate — and match both. Better still, match on the suffix as a last
resort and error only if that is ambiguous.

This matters because `drop` is the escape hatch: `index` prunes vanished files, but if you want to
remove one file's rows without re-walking the tree, `drop` is the verb, and it currently refuses
the common invocation.

### T5. `all_chunk_bodies` is now dead code

`cargo build` warns it. S7 removed its last caller. Delete it — or, if it is kept for the
milestone-2 path, mark it `#[allow(dead_code)]` with a note, because the next person will delete
it and it is the natural implementation for a future "dump all bodies" feature.

### T6. `--path` scope resolution still uses process CWD, not `--root`

Carried from r3's S8 and unaddressed. `--root` is a global flag, but `canonicalize(Path::new(p))`
resolves `--path` against the process working directory. Running from a subdirectory with
`--root ..` scopes the search to the wrong tree. Pick one base (I would use `--root`) and document
it.

### T7. `scan`'s `count` parameter is now overloaded in a way that invites the T3 bug

`vi.scan(&qvec, vec_meta.count as usize)` reads as "scan the whole thing", which is what it does.
But the function's contract is "top-k", and passing `count` as `top_k` makes it "score everything,
sort everything, return everything". That is a legitimate use, but it means the caller is
responsible for knowing that scoped search is O(n) in both time and allocation. Worth a named
helper — `scan_scoped(&qvec, &allowed, k)` — so the cost is visible at the call site instead of
hidden in an argument.

---

## Spec vs code (separate heading, per your request)

You asked me to separate "code wrong" from "spec stale". Here is the split.

### Spec is stale (code is right, spec should change)

1. **§3 storage layout** — still describes EGR1 with no rowid map. Code writes EGR2:
   `magic | dim | count | reserved | scales[dim] | rowids[count] | rows[count*dim]`. §12.3 asks the
   reviewer to check the byte layout against §3, and that check fails purely because the spec was
   not updated. **Highest priority spec fix** — it makes the audit checklist produce a false
   finding.
2. **§7 `(path,size,mtime,blake3)`** — code checks `(path,size,mtime)`. See the R1 decision below.
3. **§7 `[-k N]`** — actual flag is `--k N`. Either add `short = 'k'` or fix the spec.
4. **§9.3 "`search --path` is SQL `LIKE '%…%'` — substring, not glob"** — now wrong twice over.
   The code is separator-aware and escaped; the gap no longer exists in that form. Replace with the
   real remaining gap: *scoped search is correct but scans the full index (T3)*.
5. **§9** — add: `drop` cannot remove a vanished path given as a relative path (T4); `index` does
   not hash contents for the skip decision (R1); `target` is excluded by component name anywhere
   (T2).
6. **§2.2** — now accurate on both paths (S4 fixed the write path). Worth a sentence saying the
   streaming rebuild is the thing that honors it, so a future contributor does not "simplify" it
   back to `all_chunk_bodies`.

### Code is wrong (spec is right, code should change)

1. **T1** — index artifacts committed. Nothing in the spec says to do this; it is an accident.
2. **T4** — R5 half-fixed.
3. **T2** — `target` over-reach; §7 says "walk excludes the index's own directory, `.git`,
   `target`", which reads as the project's `target`, not every `target` on disk.

### Spec-plus (code does more than the spec describes — fine, but document it)

- `ids_under_scope` / `match_indexed_paths` / `escape_like` — new scoping primitives, not in §7.
- `rebuild_vectors_streaming` / `rebuild_vectors_from_db` — the two rebuild strategies, not in §3
  or §9.1. §9.1 still says "vector file is fully rebuilt on every index run", which is true but no
  longer describes *how*, and the drop path no longer rebuilds at all.
- `VecBatch::MAX = 64` — a real design constant that belongs in the spec, because it is the thing
  that bounds RSS.

---

## The R1 decision you asked for

**Recommendation: hash on write. Do not accept the `(path,size,mtime)` tuple.**

Reasoning, in order of weight:

1. **The failure mode is silent and confident.** A same-size edit with a preserved mtime serves
   yesterday's text with a correct-looking result line. Every other bug in this series announces
   itself — a panic, an error, a wrong count. This one looks like a correct answer. For a search
   tool that is the worst possible failure shape, and it is the one class of bug an agent will
   never notice and never report.

2. **The cases are not exotic.** `git checkout` of a same-length line, a formatter that preserves
   byte count, `sed -i` on a fixed-width field, a build that regenerates an identically-sized
   artifact, an editor that restores mtime on save. I reproduced it with a 4-byte file in one
   `python3` call. This is not a theoretical race.

3. **The cost is smaller than it looks, and it is already paid.** `cmd_index` already calls
   `read_to_string(f)` on every file before the skip check — the whole file is in memory anyway.
   `blake3` on a 32 MB cap runs in single-digit milliseconds and is SIMD-accelerated. You are not
   adding an I/O pass; you are adding a hash of bytes you already have. The honest cost is
   "hash every file on every run", which for a 10k-file tree is well under a second.

4. **The data model already supports it.** `chunks.hash` is written per chunk today and never read
   for the skip decision. Add a `files(path PRIMARY KEY, size, mtime, hash)` table (or reuse the
   first chunk's row) and compare `blake3(file) == stored`. The spec's tuple becomes true again
   with no schema invention.

5. **The counter-argument is weak.** "Hashing is expensive on large trees" is true and irrelevant:
   you already read every file to chunk it, and the skip path exists precisely to avoid the
   *expensive* part (chunking + embedding), not the cheap part (reading + hashing). If a user has a
   tree where hashing is the bottleneck, they have files over 32 MB, which are skipped anyway.

If you genuinely want to keep the tuple, then **change the spec and say why** — but do not leave
§7 claiming a check the code does not perform. That is the one thing §12.7 forbids. My preference
is strongly to implement the hash; it is maybe 20 lines and it closes the only silent-wrong-answer
bug left in the tool.

**On R7 (embedder ×4):** leave it for milestone 2 as you planned, with one condition — make sure
`build_embedder()` lands *in the same commit* as the real model, not after. If the ONNX backend
lands first and the four call sites are still constructing `StubEmbedder::new(STUB_DIM)` inline,
`search` will silently use the stub against an index built by the real model, and the model-swap
gate will fire on every query. That is a confusing failure with a clear cause, and it is avoidable
by doing the refactor first.

**On S9 (rowid-ascending validation):** agree it is cheap and unscheduled. When you do it, also
assert `rowid > 0` and that the rowid set has no duplicates — the EGR2 map is the last line of
defense against DB/vector drift, and a malformed map is worse than a missing one because it fails
silently.

**On N4-followup (chunk char cap):** your caveat is correct and I accept it. Pieces are capped at
2000 chars; a whole chunk can reach `2000 * 121` chars in the pathological case (121 max lines of
2000-char pieces). For a real embedding model with a token limit, that is the number that matters,
not the piece size. It belongs with milestone 2's chunker edit, as you said. Worth writing into §4
now so it is not lost: "piece size is capped; chunk size is bounded by `MAX_PIECE_CHARS ×
CHUNK_MAX_LINES` and is not independently capped."

---

## Priority for the next commit

1. **T1** — `git rm --cached egr/` + `.gitignore`. Do this first; it is one command and it stops
   the leak from growing with every future commit.
2. **R1** — hash on write. The last silent-wrong-answer bug.
3. **T4** — make `drop` resolve relative paths against the root when canonicalization fails.
4. **Spec sync** — §3 (EGR2), §7 (tuple, `-k`), §9.3, §9 additions. Do it in the same commit as
   the code so the next audit does not produce false findings.
5. **T2** — narrow `target` to a root-relative prefix, or document it as reserved.
6. **T3** — scope-aware scan. Not urgent at current scale; becomes urgent at 1M chunks.
7. **T5, T6, T7** — dead code, `--root`/`--path` base, named scoped-scan helper.

---

## The honest summary

This commit did what it claimed. S2, S3, S4, S7, S10 are all genuinely fixed, and the two claims I
most wanted to break — streaming-rebuild byte identity and drop-without-reembed — held up under
adversarial probing, including a real 4000-chunk corpus and a byte-level comparison. The
`escape_like` helper is the right abstraction, applied consistently, which is exactly what r3 said
was missing. The two-pass streaming tradeoff is the correct call and I would not change it.

What is left is smaller and more mundane than previous rounds: a committed index directory that
leaks the implementer's `/tmp` paths, a `drop` that only works with absolute paths, a `target`
exclusion that is still over-broad, and a scoped scan that is correct but O(n). Plus the one
deliberate deferral, R1, which I would now promote to must-fix because it is the only remaining
bug that produces a confident wrong answer.

The spec is three commits behind and that is starting to cost real audit time — I spent part of
this pass distinguishing "code wrong" from "spec stale" instead of finding bugs. Sync it in the
next commit.
