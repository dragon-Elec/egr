# egr — round 2: verification of the fix commit

Reviewer: Saffron · 2026-11-09
Subject: commit `0d29f41` — "fix: REVIEW.md findings B1-B3, N1-N9, M1-M4"
Method: full re-read of all five files (1,234 lines) + black-box re-probe of every claimed fix.

---

## Scoreboard

| ID | Claim | Verdict |
|---|---|---|
| B1 | signed int8 decode | **FIXED** — verified |
| B2 | rowid map in file (EGR2) | **FIXED** — verified |
| B3 | incremental skip | **FIXED** — verified |
| N1 | truncation panic | **FIXED** — verified |
| N2 | status/search disagreement | **FIXED** — verified |
| N3 | empty chunks | **FIXED** — verified |
| N4 | bytes vs chars | **FIXED** — verified |
| N5 | path canonicalization | **FIXED** — verified |
| N7 | `--force` destructive-first | **FIXED** — verified |
| N8 | delete+insert atomicity | **FIXED** — verified |
| N9 | stub under-fill | **FIXED** — verified |
| M1 | FTS errors swallowed | **FIXED** — verified |
| M2 | resolve silent drop | **FIXED** — verified |
| M4 | telemetry undercount | **PARTIAL** — new bug, see R3 |
| M3 | over-broad `egr` exclusion | **NOT FIXED** — see R2 |
| M6 | hardcoded embedder | **NOT FIXED** — see R7 |
| H2 | prune vanished files | **FIXED** — verified |
| H3 | drop path mismatch | **FIXED** — verified |
| H4 | double embed / batch=1 | **FIXED** — verified |
| L1 | WAL sidecars | **FIXED** — verified (no sidecars remain) |
| L3 | silent clamp | **FIXED** — verified |
| L2 | `-k` short flag | **NOT FIXED** — see R8 |

Tests: 5 → 9, all passing. Build: 2 warnings (one dead method, one needless `mut`).

This is a good fix commit. The three blockers are genuinely gone, not papered over — I re-ran
the exact reproductions from round 1 and they now behave correctly. What follows is what the
fixes missed and what they introduced.

---

## What the fixes got right (worth saying explicitly)

**The EGR2 format is the right call, and better than what I recommended.** I suggested a
`vectors.idx` sidecar. The implementer put the rowid map *inside* `vectors.bin` instead, with the
comment "so DB and vectors can never drift apart as two sidecar files could." That is a stronger
guarantee than mine: one atomic artifact, one `rename(2)`, no window where the two disagree.
Verified with sparse rowids `[7, 42]` — the regression test `sparse_rowids_map_correctly` covers
exactly the case that broke in round 1.

**`validate()` is the right shape.** Exact file-size arithmetic against the header, dim sanity
bound, and an error message that names the rebuild command. `scan` can no longer panic because
`open` refuses to hand it a bad file. Verified: truncated to 38 bytes now gives
`vector file truncated/corrupt: 38 bytes, header claims 1580 — killed write or full disk; rerun
egr index to rebuild`.

**The error contract in main.rs's header comment is now enforced, not aspirational.** Malformed
FTS queries return `Error: fts5: syntax error near "AND"` with exit 1 instead of a silent empty
list. That was M1, and it was the worst agent-ergonomics bug in the tool.

**`select_nth_unstable_by` in `scan`** fixes the O(n log n) full sort I flagged under §8. That
was a spec-vs-code gap where the spec's 10ms claim was unachievable; the code now matches the
claim's shape.

---

## New findings

### R1. The incremental skip drops blake3, and the spec still promises it

Spec §7: "incremental: skip files whose **(path,size,mtime,blake3)** match."
`store::file_unchanged` (store.rs:91) checks only `path, size, mtime`. The `hash` column is still
written per chunk but never read for the skip decision.

Reproduced — rewrite a file with different content, same size, restore the mtime:

```
before: AAAA\n     after: BBBB\n     (size 5, mtime unchanged)
$ egr index .
indexed: 1 of 1 files | 1 unchanged | 1 chunks
$ egr search BBBB --show
 1. 0.016 .../f.txt:1
    | AAAA          <-- stale body, silently
```

This is a real regression against the contract, and it is the exact class of bug the spec's
`(path,size,mtime,blake3)` tuple exists to prevent. It matters most for the cases that actually
happen: `git checkout` of a same-length line, a formatter that preserves byte count, an editor
that restores mtime, a build that rewrites a generated file identically sized. The tool reports
"1 unchanged" and serves the old text.

The fix is cheap and the data is already there: `SELECT hash FROM chunks WHERE path=?1 LIMIT 1`
and compare to `blake3(file)`. The cost is hashing every file on every run — which is the honest
price of the guarantee the spec makes. If that cost is unacceptable, change the spec to
`(path,size,mtime)` and say so; do not leave the spec claiming a check the code does not perform.
That is §12.7: "anything in this spec the code ignores is a finding."

### R2. M3 was not fixed — any directory named `egr` is still excluded

`is_noise_dir` (main.rs:96) is unchanged: it rejects a path if **any** component is `egr`, `.git`,
or `target`. Reproduced:

```
$ mkdir -p docs/egr && echo "legit content" > docs/egr/notes.md
$ egr index .
indexed: 1 of 1 files | no skips | 1 chunks
$ egr status
      1  /tmp/.../other.txt        <-- docs/egr/notes.md silently absent
```

The file is not counted as skipped, not warned about, and not in `stats` at all — it is filtered
out of `files` by `files.retain(|f| !is_noise_dir(f))` at main.rs:140 *after* `collect_files`
already counted it in `stats.seen`. So the telemetry line says "1 of 1 files" while two files
existed. The index's own directory is already excluded correctly by the walk root; the component
check is pure over-reach.

Note this also means `docs/egr/` is invisible to `prune_missing_under`, so it can never be
cleaned up either.

### R3. `>32MB` files are counted twice

main.rs:142–151 pre-counts oversized files into `stats.too_big`, then the main loop at :170
counts them again:

```
$ ls: small.txt (5 B), big.txt (33 MB)
$ egr index .
indexed: 1 of 2 files | 2 >32MB | 1 chunks
warning: 2 files skipped (>32MB)      <-- one file
```

The `let _ = over_count;` at main.rs:172 is the tell — the pre-pass was meant to be a different
count and the variable was orphaned. §2.5 is about telemetry being *true*; a doubled skip count
is a new silent lie in the code that was supposed to remove them. Delete the pre-pass entirely
(the main loop already handles the cap correctly and before reading).

### R4. `--path` uses SQL `LIKE`, so `_` and `%` in real paths match the wrong files

`ids_under_prefix` (store.rs:212) and `prune_missing_under` (store.rs:147) both build
`LIKE '{prefix}%'` with the raw path. SQL `LIKE` treats `_` as "any single character" and `%` as
"any run". Reproduced:

```
dirs: a_b/ and axb/, both containing "needle"
$ egr search needle --path a_b
 1. 0.033 .../axb/f.txt:1      <-- leaked, outside the requested scope
 2. 0.033 .../a_b/f.txt:1
```

`axb` matched because `a_b` means "a, any char, b". Any path containing an underscore — which is
most real paths, and every path under a `snake_case` project — silently over-matches. `%` in a
filename would be worse.

This is a *new* bug introduced by the H1 fix: round 1's `--path` filtered only the lexical leg;
now it filters both legs but with a wildcard-injection hole. Fix: `WHERE path LIKE ?1 ESCAPE '\'`
with `_`/`%`/`\` escaped in the prefix, or better, drop LIKE and use
`WHERE path = ?1 OR path GLOB ?2` with a properly escaped glob, or store a `dir` column and match
on it. The spec's §9.3 already admits "substring, not glob" — it should now admit "wildcard
injection" too, or the code should stop using LIKE.

### R5. `drop <path>` cannot remove a file that no longer exists

`cmd_drop` (main.rs:363) canonicalizes the argument first, and `canonicalize` fails on a missing
path:

```
$ rm a.txt
$ egr drop a.txt
Error: path not accessible: a.txt
$ egr status
      1  .../a.txt        <-- still indexed, and now unremovable by path
```

The one moment you most want `drop` to work is when the file is already gone. `index` prunes it,
but `drop` is the explicit verb and it refuses. Fix: if `canonicalize` fails, fall back to
`root.join(arg)` and/or a suffix match against stored paths, or match on the raw string too. A
`drop` that cannot drop is a bad verb.

### R6. `drop --all` does not checkpoint or truncate the WAL

§12.1 asks specifically: "does `drop --all` clean WAL sidecars?" Verified: no `-wal`/`-shm` files
remain after the process exits (SQLite checkpoints on clean close), so the literal answer is yes.
But the DB file is not vacuumed and `drop_all` (store.rs:190) runs two `DELETE`s outside a
transaction — a crash between them leaves `chunks` empty and `chunks_fts` populated, which is
exactly the drift the EGR2 format was designed to prevent on the vector side. Wrap both in one
transaction, and add `PRAGMA wal_checkpoint(TRUNCATE)` so the on-disk state is unambiguous.
Low severity (the next `index` repairs it), but it is a one-line consistency win.

### R7. M6 stands — the embedder is still constructed at four call sites

`StubEmbedder::new(STUB_DIM)` appears in `cmd_index`, `cmd_search`, `cmd_status`, and `cmd_drop`.
§5: "Registry rows are config data… Adding a model must not require code changes." Adding one
still requires editing four functions. This was not in the fix commit's scope, so it is not a
missed promise — but it is the single thing most likely to make milestone 2 painful, and it is
four lines to fix now. Introduce `fn build_embedder() -> Box<dyn Embedder>` and have all four
call it.

### R8. `-k` still does not work; spec still says `-k`

Unchanged from round 1. §7 line 1: `egr search <query> [-k N]`. Actual: `--k` only.
`egr search apple -k 5` → `error: unexpected argument '-k' found`. Either add `short = 'k'` to
the arg or fix the spec. Trivial, but it is a documented CLI surface that does not exist.

### R9. `scan` still allocates a `Vec` of every row

`scored: Vec<(u32, f32)> = Vec::with_capacity(self.count)` (search.rs:81) — 16 bytes × count,
so 16 MB at 1M chunks. The `select_nth_unstable_by` fixed the *sort* complexity, but the
allocation is still O(n) resident. §2.2 says "the kernel page cache is the only in-memory copy of
vectors"; a 16 MB scored buffer is not vectors, so this is not a violation, but it is avoidable
with a bounded `BinaryHeap<(OrderedFloat, u32)>` of size `top_k`. At the stated 1M target it is
16 MB, which is fine on 8 GB — flagging it as the last piece of the §8 claim that is still
allocation-shaped rather than streaming. Low priority; measure before changing.

### R10. `dequant_row` is dead code and the only thing testing the decode path

`cargo build` warns `method dequant_row is never used`. It exists solely so
`quantization_roundtrip_signed` can assert the decode. That is a legitimate reason to keep it —
but it should be `#[cfg(test)]` or `#[allow(dead_code)]` with that comment, otherwise the next
person deletes it and silently removes the B1 regression test's teeth.

---

## On the spec, given the fixes

Three spec statements are now out of date and should be corrected in the same pass, because a
spec that describes a previous version of the code is worse than no spec:

1. **§7's `(path,size,mtime,blake3)`** — either implement the hash or change the tuple (R1).
2. **§3's storage layout** — still describes `EGR1` with no rowid map. The code writes `EGR2`
   with `rowids: count * i64` between scales and rows. §3 and §12.3 both ask the reviewer to
   check the byte layout against the spec; that check now fails on the magic and the layout, not
   because the code is wrong but because the spec was not updated. Update §3 to EGR2.
3. **§9.3's "`search --path` is SQL `LIKE '%…%'` — substring, not glob"** — the code now uses
   `LIKE 'prefix%'`, which is a different (and wildcard-vulnerable) thing (R4).

Also worth adding to §9 as a pre-declared gap: **`drop` cannot remove a vanished path** (R5), and
**`index` does not hash file contents for the skip decision** (R1) if that is the intended
tradeoff.

---

## Priority for the next commit

1. **R1** — the skip check is a correctness bug against a documented promise. Same-size edits
   serve stale text. This is the one that will bite a user and be hard to explain.
2. **R4** — wildcard injection in `--path` and prune. Underscore paths are not exotic.
3. **R2** — finish M3; drop the component check, keep the root-prefix exclusion.
4. **R3** — delete the double-count pre-pass. One-line.
5. **R5** — make `drop` work on vanished paths.
6. **R7** — `build_embedder()` before milestone 2, not after.
7. **R6, R8, R9, R10** — small, do them while you are in the file.

---

## The honest summary

The three blockers are fixed properly, and the EGR2 format is a better answer than the one I
proposed. The error contract is real now. Nine tests, and the new ones test the right things —
signed roundtrip, sparse rowids, truncation, CJK boundaries, blank lines.

What is left is a different class of problem: the fixes were applied at the point of the symptom
and did not always propagate to the spec or to the neighbouring code path. `--path` got a scope
filter and inherited a wildcard bug. The skip check got a multi-chunk fix and lost the hash. The
telemetry got a skip counter and double-counts. That is normal for a fast fix commit, and it is
why this pass exists.

The one I would not ship without: **R1**. A search tool that confidently returns yesterday's text
because the file happened to be the same size is worse than one that re-indexes too often.
