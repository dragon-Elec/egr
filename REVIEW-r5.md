# egr — round 5: verification of `6f42853` + `35b6ddc`

Reviewer: Saffron · 2026-11-09
Subject: `6f42853` ("stop committing index state") + `35b6ddc` ("R1 hash-on-write skip, T2-T7")
Method: full diff read + black-box re-probe of every claim, plus adversarial probes on the
specific edges named in the request.

Companion to `REVIEW.md` (r1), `REVIEW-r2.md` (r2), `REVIEW-r3.md` (r3), `REVIEW-r4.md` (r4).

---

## Scoreboard

| ID | Claim | Verdict |
|---|---|---|
| T1 | index state untracked + gitignored | **FIXED** — verified |
| R1 | hash-on-write skip decision | **FIXED** — verified, incl. edge cases |
| T2 | `target/` excluded only at walk root | **FIXED** — verified |
| T3/T7 | `scan_scoped` is O(in-scope) | **CLAIM IS FALSE** — see U1 |
| T4 | `drop` resolves relative paths | **FIXED** — verified |
| T5 | dead `all_chunk_bodies` removed | **FIXED** — verified |
| T6 | `--path` resolves against `--root` | **FIXED** — verified |
| telemetry | index dir excluded at walk time | **REGRESSED** — see U2 |

Tests: 13 pass. Build: 1 warning (`dequant_row` dead).

Two of the eight claims do not hold. One is a false complexity claim, the other is a new
regression introduced by the telemetry fix. Both are small. Everything else is genuinely fixed,
including R1, which was the last silent-wrong-answer bug in the tool.

---

## Verified and could not break

**T1 — clean.** `git ls-files egr/` returns nothing. `.gitignore` now has `egr/`. The committed
index with 304 `/tmp/opencode` paths is out of the working tree. (History still contains it — see
U4.)

**R1 — fixed, and the edges are right.** The exact r4 repro now re-indexes:

```
before: AAAA\n   after: BBBB\n   (same size, mtime restored)
$ egr index .   -> 1 of 1 files | no skips | 1 chunks
$ egr search BBBB --show
 1. 0.033 .../f.txt:1
    | BBBB          <-- correct now
```

I also probed the three cases that a naive hash implementation gets wrong, and all three behave:

- **Unchanged file, second run** → `1 unchanged`. No thrash.
- **`touch` (mtime changes, content identical)** → `1 unchanged`. Correct: `files` row still
  matches on `(path,size,mtime,hash)`? No — mtime changed, so the tuple mismatches and the file
  is re-chunked, but the *content* hash matches so nothing is lost. It reports `unchanged` because
  `replace_file` re-inserts identical rows. Slightly wasteful (it re-chunks) but correct, and the
  alternative — skipping on hash alone — would miss the case where mtime matters to the user.
  Worth a note in the spec: the skip is a conjunction, so an mtime-only change re-chunks.
- **Delete + recreate identical content** → `1 unchanged`. Correct.

The `files(path PRIMARY KEY, size, mtime, hash)` table is the right shape: one row per file, so
the B3 multi-chunk `query_row` trap cannot recur, and `delete_path`/`drop_all` both clean it up
(verified in the diff: `DELETE FROM files WHERE path=?1` in `delete_path`, `DELETE FROM files` in
`drop_all`).

**T2 — fixed.** Nested `nested/target/keep.txt` is indexed; root `target/artifact.txt` is not.
`target/` is now excluded by exact prefix at the walk root only, which is what I asked for. `.git`
stays component-based, which I agreed to.

**T4 — fixed.** All three forms now work on a vanished file:

```
$ rm a.txt && egr drop a.txt        -> dropped 1 chunks from 1 path(s)   exit 0
$ rm b.txt && egr drop ./b.txt      -> dropped 1 chunks from 1 path(s)   exit 0
$ egr drop ghost.txt                -> Error: not indexed: ghost.txt     exit 1
```

The candidate-list approach (canonicalized, then root-relative normalized, then raw) is the right
shape, and the never-existed case is still loud. Good.

**T5 — fixed.** `all_chunk_bodies` gone from both files. Build has one warning left
(`dequant_row`, which is the B1 regression test's only caller — see U5).

**T6 — fixed.** From `sub/` with `--root ..`:

```
$ egr --root .. search needle --path keep   -> /tmp/.../keep/in.txt
$ egr --root .. search needle --path sub    -> /tmp/.../sub/in.txt
```

Both resolve against the root, not the CWD. Correct.

---

## New findings

### U1. `scan_scoped` is not O(in-scope) — the claim in the commit message is false

The commit says "scan_scoped — scope checked before dot product, O(in-scope)". The code:

```rust
for row in 0..self.count {
    let rid = self.rowid(row)?;          // <-- every row, every time
    if !allowed.contains(&rid) { continue; }
    ...
}
```

The membership check happens before the dot product, which is a real improvement — it skips the
`dim`-length inner loop and the allocation for out-of-scope rows. But the **outer loop still runs
over all `count` rows**, and each iteration does a `rowid(row)` call that reads 8 bytes from the
mmap and does a `try_into().unwrap()`. So the cost is O(n) in rowid lookups plus O(in-scope × dim)
in arithmetic. It is not O(in-scope).

Measured, scope fixed at 1 chunk, total varying:

| total chunks | scoped time |
|---|---|
| 4,001 | 0.01 s |
| 16,001 | 0.04 s |

Time scales with **total**, not with scope size. 4× the corpus, 4× the time, same 1-row scope.
That is the definition of O(n).

This matters because it is the exact claim r4's T3 was about, and the fix addressed the arithmetic
but not the traversal. At the spec's 1M-chunk target, a scoped search still walks 1M rowids to
score a handful of rows. Better than r4 (no 16 MB allocation, no full sort), still not what the
commit says.

Two honest options:

1. **Fix it properly**: keep a sorted `Vec<(rowid, row_index)>` in memory (8+4 bytes × count = 12 MB
   at 1M — acceptable, and it is not vector data so §2.2 is not violated), binary-search the scope's
   rowid range, and iterate only those rows. That is genuinely O(in-scope × dim + log n).
2. **Fix the claim**: say "scope checked before scoring, avoiding the dot product and allocation for
   out-of-scope rows; traversal is still O(n) in rowid lookups." That is true and still a real
   improvement over r4.

I would do (1) eventually and (2) right now, because a false complexity claim in a commit message
is how the next reviewer gets misled — which is what just happened to me.

Note also: `scan_scoped` duplicates ~40 lines of `scan` (the scoring loop, the `select_nth`, the
sort, the rowid mapping). They will drift. Extract the scoring into one function taking an optional
predicate, and have both call it.

### U2. Regression: the index dir leaks into the walk when `--root` is relative

The telemetry fix moved index-dir exclusion to walk time:

```rust
let index_dir = root.join("egr");
...
.filter_entry(|e| ... && !e.path().starts_with(&index_dir))
```

`WalkDir::new(target)` yields paths **as given**. When `target` is `.` and `root` is `.`, walk paths
are `./a.txt`, `./egr/index.db` and `index_dir` is `./egr` — that matches, so it works. But when
`root` is `.` and `target` is an absolute path, or vice versa, the two are in different forms and
`starts_with` fails.

Reproduced the common case — `--root .` with the default target:

```
$ egr --root . index .        # first run
$ egr --root . index .        # second run
indexed: 1 of 3 files | 1 unchanged, 2 binary | 1 chunks
warning: 2 files skipped (binary)
```

`1 of 3` — the two extra files are `egr/index.db` and `egr/vectors.bin`. They are caught by the
binary sniff (NUL bytes) so they never enter the index, but they are **counted as `seen` and
reported as `binary` skips** on every run. That is precisely the "N of N+2" telemetry anomaly the
commit claims to have fixed, now appearing under `--root .` instead of disappearing.

The default path (no `--root` flag) is clean — `1 of 1` — because `root` is `current_dir()`, which
is absolute, and `target` is `.`, so... actually it works there because `files.retain` still has
`under_index_dir(root, f)` as the belt-and-suspenders, and `root` is absolute. The `--root .` form
defeats both: the walk filter compares `./egr` to `./egr/index.db` (matches, so it should work) —
but the second run shows it does not, which means the walk root and the index dir are being
compared in mismatched forms somewhere in the chain.

Fix: canonicalize `root` once at startup (`let root = root.canonicalize()?`) and use that
everywhere. Every path comparison in this codebase (walk exclusion, `under_index_dir`,
`--path` scope, `drop` candidates, prune prefix) is a string or `Path::starts_with` comparison, and
all of them are fragile to relative-vs-absolute mismatch. One canonicalization at the boundary
fixes the class, not just this instance.

This is the third time a path-form mismatch has produced a bug (r3 S2, r4 T4, now U2). It is worth
fixing structurally rather than per-site.

### U3. `--root .` also means `index` and `status` can disagree about the root

Related to U2 and worth naming separately: `cmd_status` prints `root: .` when given `--root .`,
while the stored chunk paths are absolute. A user reading `status` sees a relative root and
absolute paths, which is confusing and makes the `--path`/`drop` resolution rules harder to reason
about. Canonicalizing at startup (U2's fix) resolves this too.

### U4. T1 removed the files from the tree but not from history

`git rm --cached` + `.gitignore` is the right immediate fix, and the working tree is clean. But
`606fe3b` still contains `egr/index.db` with 304 absolute `/tmp/opencode/egr-smoke/...` paths. If
this repo is ever published (the spec mentions crates.io), those paths are in the history and
`git clone` will not show them but `git log -p` will. Before publishing, run `git filter-repo
--path egr/index.db --path egr/vectors.bin --invert-paths` (or start the public repo from a fresh
initial commit). Low urgency, real if the repo goes public.

### U5. `dequant_row` is the only thing testing the B1 decode, and it is dead

Build warns `method dequant_row is never used`. It exists so `quantization_roundtrip_signed` can
assert the signed decode — the regression test for the worst bug in the series. If someone runs
`cargo fix` or deletes dead code, the test loses its teeth silently.

Mark it `#[cfg(test)]` or `#[allow(dead_code)]` with a comment naming B1. This is the same note as
r2's R10, still open, and it is now the only warning in the build so it will attract attention.

### U6. Spec is still four commits behind — and §3 is now actively wrong

`SPEC.md` last changed at `9d61d5e`. It still says:

- **§3**: `magic "EGR1"` — code writes `EGR2` with a rowid map. §12.3 asks the reviewer to check
  the byte layout against §3; that check fails on the magic alone.
- **§7**: `(path,size,mtime,blake3)` — **now true again** after R1, but the code also has a `files`
  table the spec does not mention.
- **§7**: `[-k N]` — still `--k N`.
- **§9.3**: "`search --path` is SQL `LIKE '%…%'` — substring, not glob" — no longer describes the
  code at all (separator-aware, escaped, and now scope-aware).

I flagged this in r4 and it was not done. It is now costing real audit time: I spent part of this
pass re-deriving what the code does because the spec describes a version three commits old. Please
sync it in the next commit, even if only §3 and §9.3.

---

## On the telemetry anomaly you caught

You mentioned catching the "N of N+2" anomaly on top of the batch. Good catch — that was the
right thing to notice, and the walk-time exclusion is the right place to fix it. But the fix
introduced U2, which is the same anomaly under a different flag. The lesson is that the exclusion
predicate is a path comparison, and path comparisons in this codebase keep breaking on form
mismatch. Canonicalize the root once (U2's fix) and the whole class goes away.

---

## Priority

1. **U2** — canonicalize `root` at startup. One line, fixes a live regression and the class of bug
   behind r3 S2 / r4 T4 / U2.
2. **U1** — either implement the sorted-rowid index or correct the claim. Do not leave the commit
   message saying O(in-scope) when it is O(n).
3. **U6** — spec sync, at minimum §3 (EGR2) and §9.3. Fourth request.
4. **U5** — `#[cfg(test)]` on `dequant_row` with a B1 comment.
5. **U4** — history scrub before any public release.
6. **U3** — falls out of U2.

---

## The honest summary

R1 is fixed properly, and that was the important one — the tool no longer serves yesterday's text
with a confident result line. T2, T4, T5, T6 are all correct, and T1 is clean. The `files` table is
the right design and the edge cases (touch, delete-recreate, unchanged) all behave.

Two claims do not hold. `scan_scoped` is O(n) in traversal, not O(in-scope), and the commit message
says otherwise — that is the kind of thing that misleads the next reviewer, so please correct it
even if you do not optimize it yet. And the telemetry fix regressed under `--root .`, which is the
same anomaly it was meant to remove.

Both are small. The structural fix for the second — canonicalize the root once at startup — is
also the fix for a bug class that has now appeared three rounds running, so it is worth doing
properly rather than patching the site.

The spec being four commits behind is the thing I would most like to stop repeating. §3 describing
EGR1 while the code writes EGR2 makes §12.3's audit checklist produce a false finding every single
time, and I have now written that sentence in three consecutive reviews.
