# egr — implementation audit against SPEC v0.1

Reviewer: Saffron · 2026-11-09
Scope: `src/main.rs`, `src/store.rs`, `src/chunker.rs`, `src/embedder.rs`, `src/search.rs` (921 lines)
Method: full read + black-box probing of the built binary. Every finding below was reproduced, not inferred.

Baseline: `cargo test` → 5 passed. The green suite is misleading; see B1 and §"Test gaps".

---

## Verdict

The architecture is right and the spec is unusually good. The implementation is a competent
skeleton with **three blockers that make the vector leg actively wrong**, and a set of
correctness gaps that the current test suite cannot see. Milestone 2 should not start until
B1–B3 are fixed, because a real model would inherit all three and mask them behind better
BM25-adjacent recall.

The single most important sentence in this review: **the vector half of "hybrid" does not
currently work.** It is not "BM25-driven in v1" as the spec claims — it is BM25 plus noise that
can outrank correct results.

---

## Blockers

### B1. int8 dequantization is inverted — the vector leg is noise

`store::write_vectors` encodes symmetric int8 correctly: `q = round(v/scale * 127) as i8`,
pushed as `q as u8` (two's complement). For `v = -1.0` that stores byte `129`.

`search::VectorIndex::scan` (search.rs:52) decodes it as if it were biased-unsigned:

```rust
let v = (bytes[i] as f32 - 127.5) / 127.5 * scales[i];
```

Measured on a real index file (256-dim, one row):

| original | stored byte | dequantized |
|---|---|---|
| -1.0000 | 129 | **+0.0118** |
| -0.5000 | 129 | **+0.0059** |
| +0.5000 | 127 | **-0.0020** |
| +1.0000 | 127 | **-0.0039** |
| 0.0000 | 0 | **-1.0000** |

Every negative component becomes a tiny positive. Every zero becomes -1.0. 128 of 256 dims
dequantized to exactly -1.0. The sign is inverted and the magnitude destroyed. Cosine ranking
over this is not degraded, it is meaningless.

Fix:
```rust
let q = bytes[i] as i8 as f32;
let v = (q / 127.0) * scales[i];
```

**Why the test suite missed it:** `search::tests::roundtrip_scan` uses one-hot vectors
(`v[i] = 1.0`, everything else 0). Under the broken decode, the "1.0" dim reads -0.0039 and the
"0.0" dims read -1.0, so the test is asserting on a space where the intended answer happens to
still win the argmax. It passes for the wrong reason. A roundtrip test with **negative values**
would have caught this on day one.

### B2. Row order ≠ rowid order after any deletion

Spec §3: "Row order == `chunks.rowid` ascending. v1 invariant." §12.4 asks whether this holds
"on every path (rebuild after deletion, drop --all, force)".

It does not. `cmd_search` (main.rs:219) assumes it unconditionally:

```rust
.map(|(row, s)| (row as i64 + 1, s)) // rowid starts at 1
```

`drop <path>` deletes DB rows but never rewrites `vectors.bin`, so the file keeps stale rows and
row *i* stops corresponding to rowid *i+1*. Reproduced:

```
before drop:  chunks: 3,  vectors: 3 rows
drop ./a.txt
after drop:   chunks: 2,  vectors: 3 rows   <-- already inconsistent
```

Then `search banana --show` returns `./c.txt` with no body and dies with
`Error: Query returned no rows`. Rowids are also not contiguous after a delete — a re-added file
gets rowid 4 while its vector sits at row index 2:

```
chunks: [(2,'./b.txt'), (3,'./c.txt'), (4,'./a.txt')]
```

Two independent problems here: (a) `drop` leaves the vector file stale, (b) even a full rebuild
maps row index → rowid by arithmetic, which is only valid if rowids are dense from 1. They are
not, after any delete.

Fix, in order of preference:
1. Add a `vectors.idx` sidecar holding the rowid (u64 LE) per vector row. Row order then carries
   no meaning and the whole bug class disappears. Costs 8 B/row — 8 MB at 1M chunks, acceptable.
2. Or rebuild vectors on every `drop`, and additionally assert `count == db.count()` before
   scanning, bailing loudly on mismatch.

Option 1 is what I would do. It also unblocks the milestone-2 "append with hole reuse" plan in §9.1,
which cannot work with positional rowids.

### B3. Incremental skip is broken for every multi-chunk file

main.rs:140:

```rust
let known: Option<String> = st.db.query_row(
    "SELECT DISTINCT hash FROM chunks WHERE path=?1 AND size=?2 AND mtime=?3", ...).ok();
```

A file with more than one chunk has more than one row, so `query_row` returns
`Err(MultipleRows)`, `.ok()` turns that into `None`, and the file is treated as changed. Every
`index` run re-chunks and re-embeds every multi-chunk file. Reproduced with a 200-line file
(4 chunks):

```
indexed: 1 files (0 unchanged-skipped), 4 new chunks, 4 total
indexed: 1 files (0 unchanged-skipped), 4 new chunks, 4 total
indexed: 1 files (0 unchanged-skipped), 4 new chunks, 4 total
```

Single-chunk files skip correctly, which is why the behaviour looks fine on toy inputs. With the
stub this is a wasted millisecond; with a 314 MB ONNX model it is the difference between a usable
tool and an unusable one. The spec's headline feature — "incremental: skip files whose
(path,size,mtime,blake3) match" — does not function.

Fix: compare against a per-file hash stored once, not per chunk. Add a `files(path PRIMARY KEY,
size, mtime, hash)` table, or `SELECT count(DISTINCT hash)` and compare to 1.

---

## High

### H1. `--path` filters only the lexical leg

main.rs:225–249 applies `c.path LIKE ?` to the FTS query only. The vector scan runs over the
whole file and its hits are fused in unfiltered. Reproduced:

```
$ egr search needle --path keep
 1. 0.033 ./keep/in.txt:1
 2. 0.016 ./other/out.txt:1     <-- outside the requested path
```

`--path` is a documented CLI surface (§7) and an agent-facing scoping primitive. Silently
returning out-of-scope results is worse than not supporting it. Filter the vector hits by path
after resolve, or carry a path predicate into the scan.

### H2. Deleted files are never pruned

`cmd_index` only iterates files that exist on disk. Nothing removes DB rows for paths that
vanished. Reproduced: `rm b.txt`, re-index, and `b.txt` is still returned by `search` with its
old body. The index monotonically grows and returns hits for files that no longer exist — the
worst failure mode for a search tool, because it looks like a correct answer.

Fix: collect the set of paths seen during the walk, then `DELETE FROM chunks WHERE path NOT IN
(seen)` scoped to the indexed target. Report the count in telemetry.

### H3. `drop <path>` requires the exact stored path string

Paths are stored exactly as `walkdir` yields them, so `egr index .` stores `./a.txt`. Then:

```
$ egr drop a.txt
dropped 0 chunks from a.txt      <-- silent no-op, exit 0
$ egr drop ./a.txt
dropped 1 chunks from ./a.txt
```

A no-op that reports success is a trap for agents. Normalize to absolute canonical paths at
insert time and normalize the argument the same way in `drop`, `--path`, and the skip check.
This also fixes the `--path` LIKE fragility in §9.3.

### H4. Every chunk is embedded twice, and the second pass is unbatched

main.rs:155–156 embeds the new chunks, then discards the result:

```rust
let vecs = emb.embed_batch(&texts)?;
let _ = vecs;
```

Then main.rs:184–188 re-embeds the entire DB, one chunk at a time:

```rust
for (_, body) in &all_rows {
    let v = emb.embed_batch(&[body.clone()])?;
```

So: 2× the embedding work, and the full rebuild defeats the batch API entirely. With the stub
this is invisible; with ONNX it is a 2× wall-clock regression on the exact path the spec cares
about (§9.1 acknowledges the full rebuild, but not the double work or the batch size of 1).

Fix: batch the rebuild in groups of 32–64, and drop the dead first pass (or keep it and reuse it
for the rows it covers).

---

## Medium

### M1. FTS errors are swallowed, not just ugly

§9.7 says FTS syntax errors "are not wrapped into friendly output". The reality is worse:
main.rs:241 and :245 call `.flatten()` on the `query_map` result, which discards every `Err`.
A malformed query returns **zero hits and exit code 0** — indistinguishable from "no matches".
Reproduced: `egr search '((('` and `egr search 'AND'` both return a result list with no
diagnostic. Update the gap description, and handle the error explicitly.

### M2. `resolve` silently drops missing ids and misaligns rank↔score

store.rs:182:

```rust
if let Ok(rc) = r { out.push(rc); }
```

When an id is missing, `resolved` gets shorter but the caller still indexes `fused[rank]`
(main.rs:258–259). Ranks and scores drift apart, and the printed score no longer belongs to the
printed path. This is the mechanism behind the `Error: Query returned no rows` in B2. Make
`resolve` return `Result` and fail loudly, or return `Option` per id and skip both sides together.

### M3. Any directory named `egr` is excluded, not just the index directory

main.rs:88–90 rejects a path if **any** component is `egr`, `.git`, or `target`. Reproduced: a
project with a legitimate `egr/` subdirectory (say, `docs/egr/`) has that whole subtree silently
skipped. The intent (§7) is to exclude *the index's own directory*, which is already handled
correctly by `files.retain(|f| !f.starts_with(root.join("egr")))` at main.rs:122. The component
check is over-broad and should be dropped or narrowed to the root-relative prefix.

### M4. Telemetry undercounts skipped files

§2.5 requires "files seen, skipped-unchanged, new chunks, total, elapsed, model id". Files
skipped for being over 32 MB, binary (NUL sniff), or non-UTF8 (`read_to_string` failure) are
counted in *none* of the reported figures — `total_files` only increments after a successful
read. A user cannot tell "indexed 3 files" from "indexed 3 of 400, 397 silently dropped". Add a
`skipped` count and a reason breakdown.

### M5. Chunker brace-snap window is half the specified size

§4: "prefer to end on a closing-brace line if one occurs within 120 lines of the target end."
chunker.rs:36 searches `end..(start + CHUNK_MAX_LINES)`, i.e. 60 lines past the target, not 120.
Either the constant or the spec is wrong; they should agree. (`CHUNK_MAX_LINES = 120` reads like
it was meant as an absolute cap, while the spec describes a relative window.)

### M6. Model selection is hardcoded at four call sites

`StubEmbedder::new(STUB_DIM)` is constructed independently in `cmd_index`, `cmd_search`,
`cmd_status`, and `cmd_drop`. §5 says "Registry rows are config data… Adding a model must not
require code changes." Today, adding a model requires editing four functions. This is the exact
thing milestone 2 will trip over. Introduce a `fn build_embedder(cfg) -> Box<dyn Embedder>` now,
while it is four lines.

---

## Low

- **L1.** `drop --all` does not checkpoint or truncate the WAL (§12.1 asks explicitly). Add
  `PRAGMA wal_checkpoint(TRUNCATE)` and document whether sidecars are removed.
- **L2.** `--k` vs `-k`. §7 specifies `[-k N]`; the derive produced `--k`. `egr search x -k 5`
  errors with "unexpected argument". Either add `short = 'k'` or fix the spec.
- **L3.** Clamping is silent. §2.6 requires "out-of-range known flags clamp with a **visible
  warning**". `--k 0` returns 1 result with no warning; `--k 100000` clamps to 100 silently.
- **L4.** Dead code: `Store.dir`, `store::data_offset`, `ResolvedChunk.id`/`end_line`, the
  `Seek::seek(&mut f, SeekFrom::Start(0))` no-op at store.rs:290 (added "to silence unused
  import"), and a duplicated `t == "}"` in the chunker's brace match (chunker.rs:38).
- **L5.** Whitespace-only chunks can be emitted mid-document. The guard at chunker.rs:26 only
  covers wholly-whitespace input; a run of blank lines inside a real file produces a chunk with
  an empty body, which then gets embedded and indexed.
- **L6.** `is_indexable` opens and reads 8 KB of every file *before* the 32 MB cap is consulted
  (main.rs:130). On a large tree that is wasted I/O against exactly the files you intend to skip.
- **L7.** Success telemetry goes to stderr. Fine for humans, awkward for agents parsing stdout;
  worth a note in the spec either way.
- **L8.** `read_meta` returns `model_id: String::new()` with a comment that the authoritative copy
  is in the DB. That means `status` cannot detect a vectors.bin/DB mismatch — the exact drift B2
  produces. A 4-byte checksum or a model-id hash in the 16 reserved bytes would let `status`
  catch it.

---

## Missed in the spec (§9 is incomplete)

§12.2 asks whether any gap is *not* listed. Three are not:

1. **No pruning of vanished files** (H2). This is a correctness gap, not a performance one, and it
   is the most user-visible omission in §9.
2. **No path normalization** (H3). Relative vs absolute, `./x` vs `x`. Affects `index`, `drop`,
   `--path`, and the incremental skip. §9.3 mentions `LIKE` substring matching but not this.
3. **No non-UTF8 handling** (M4). Files that fail `read_to_string` are dropped without a count.
   For a tool that advertises "any text on disk", silently ignoring Latin-1 files is a real gap.

Also worth adding to §9: the vector file carries no integrity check, so a stale file is
undetectable (L8/B2).

---

## Test gaps

The suite is 5 tests, and none of them touch the parts that broke. Minimum additions before
milestone 2:

- `write_vectors`/`scan` roundtrip with **negative** components, asserting per-dim error < 1/127.
  (Would have caught B1.)
- `drop` then `search`: assert no error and that results still resolve. (B2, M2.)
- `index` twice on a multi-chunk file: assert `skipped_unchanged == 1`. (B3.)
- `search --path` returns only in-scope paths. (H1.)
- Delete a file, re-index, assert it is gone. (H2.)
- `drop a.txt` after `index .` removes rows. (H3.)
- Chunker: CRLF, no trailing newline, blank-line runs, and a 500k-char line with multibyte
  characters at the 2000-byte boundary. (The existing minified test uses ASCII `x`, so the
  `is_char_boundary` walk-back is never exercised.)

---

## Caveats on the spec itself

These are places where I would push back on the design, not the code.

**§8 sizing assumes a scan that does not exist yet.** The claim "1M × 256d ≈ 10ms scalar" requires
~256M multiply-adds plus dequantization, and `scan` currently allocates a `Vec` of `count` pairs
and does a **full sort** (`scored.sort_by`, search.rs:60) — O(n log n) over 1M elements, not a
top-k selection. That is closer to 100 ms than 10 ms before you count the dequant. Replace with a
bounded `BinaryHeap` of size `top_k` and measure. The spec's number may well be achievable; it is
not achievable by this code, and the spec presents it as settled.

**§5 conflates two different quantizations.** "ONNX int8 (group-wise quantized) export… 0.9997
minimum cosine vs fp32" describes the *model file's* internal quantization. §3's "symmetric int8
per dimension, per-dim max-abs scale" is the *storage* quantization, and it is a different scheme
with different error characteristics. The 0.9997 figure does not transfer to `vectors.bin`. Worth
stating the storage-quantization error budget separately (it is roughly 1/127 per dim, which for
cosine on unit vectors is fine, but it should be measured, not inherited).

**§2.3 "format must not preclude adding ANN later"** — the positional rowid assumption (B2) is
precisely what would preclude it. A sidecar rowid map is the format change that keeps the door
open, and it is much cheaper to do now than after milestone 2 ships an index format.

**§6 "top 4k"** is ambiguous. Read literally it means 4000 candidates; the code uses `k * 4`
(40 at default k). Both are defensible; the spec should say which. If the intent really is 4000,
the current 40 is starving the fusion stage.

---

## What I would do next, in order

1. Fix B1 (one line) and add the negative-value roundtrip test.
2. Add the rowid sidecar (B2) — this is the format decision, do it before any index ships.
3. Fix B3 with a `files` table.
4. Normalize paths (H3), which also fixes `--path` scoping (H1) and makes `drop` sane.
5. Prune vanished files (H2).
6. Batch the rebuild, delete the dead first pass (H4).
7. Then, and only then, start milestone 2 — behind `build_embedder(cfg)` (M6).

The good news: none of this is architectural. The storage layout, the trait boundary, the chunker
strategy, and the RRF fusion are all sound. The bugs are in the seams — quantization roundtrip,
rowid bookkeeping, and path identity — which is exactly where a skeleton with five tests is
supposed to have them. Fix the seams before you add a 314 MB model on top.

---

# Addendum — second pass, source-level review

Round 2. The first pass asked "does it behave per spec". This pass asks "what does the source
structure itself guarantee, and where does it guarantee nothing". Every item below was verified
against the binary or against the exact line cited.

## The pattern behind the bugs

Four of the five worst defects share one root cause, and it is worth naming because it predicts
where the next bug will be: **every fallible operation in this codebase is converted to a silent
success.**

| line | code | what it silences |
|---|---|---|
| main.rs:144 | `.ok()` on `query_row` | B3 — multi-chunk files never skip |
| main.rs:241,245 | `.flatten()` on `query_map` | M1 — FTS syntax errors become "no results" |
| store.rs:182 | `if let Ok(rc) = r` | M2 — missing ids drop silently, ranks desync |
| main.rs:115 | `.flatten()` on `WalkDir` | permission-denied dirs vanish from telemetry |
| main.rs:129,133 | `let Ok(..) else { continue }` | M4 — unreadable files vanish, uncounted |
| main.rs:156 | `let _ = vecs;` | H4 — work done, result thrown away |

This is not six independent bugs, it is one habit. The fix is a policy: **`?` is the default,
`.ok()` needs a comment explaining why the error is uninteresting.** An agent-facing CLI that
cannot distinguish "no matches" from "your query was malformed" from "I couldn't read the
directory" is not agent-safe, whatever §7 says.

## New findings from reading

### N1. `search` panics on a truncated or short vector file (crash, not error)

`scan` slices `self.mmap[scales_off..scales_off + scales_bytes(dim)]` (search.rs:36) and
`&self.mmap[off..off + dim]` (search.rs:48) with no length check. `read_meta` only validates the
4-byte magic. Reproduced by truncating `vectors.bin` to 38 bytes:

```
thread 'main' panicked at src/search.rs:36:41:
range end index 1052 out of range for slice of length 38
```

A panic in a CLI is a bad citizen: it prints a Rust backtrace hint instead of an actionable
error, and it exits 101 (the shell reported 0 above only because of the pipe). Truncation is not
exotic — it is what you get from a killed write, a full disk, or a half-finished `rename` on a
network filesystem. `VectorIndex::open` should validate
`mmap.len() == HEADER_FIXED + scales_bytes(dim) + count * dim` and bail with a message naming
the rebuild command. Same class as §12.1's "does `--force` handle a half-deleted index dir".

### N2. `status` reports a healthy index when `vectors.bin` is missing

Delete `vectors.bin`, run `status`: it prints the chunk count and paths, and says
`vectors: (none — index not built yet)` — while `search` on the same root hard-errors with
`No such file or directory`. The two commands disagree about whether the index is usable. Because
`read_meta` returns `model_id: String::new()` and no checksum, `status` has no way to detect the
DB/vector drift that B2 creates. Give the vector file a self-check (a checksum or model-id hash
in the 16 reserved bytes) and have `status` report the three states distinctly: *no index*,
*index present but vectors missing/stale*, *consistent*.

### N3. Blank-line runs produce empty chunks that get embedded and indexed

chunker.rs:26 guards only wholly-whitespace *input*. Mid-document, `body.truncate(last_real)`
with `last_real = 0` yields an empty body. Reproduced on a file of 70 blank lines then content:

```
chunk (1, 1, 60)      <- lines 1-60, all blank
rowid 1 bodylen 0 repr ''
```

That empty chunk is embedded (a stub vector of pure noise), inserted into FTS, and occupies a
vector row — which, given B2's positional mapping, shifts every subsequent rowid by one. Cheap
fix: skip the chunk when `body.trim().is_empty()`, and keep `start_line` advancing so line
accounting stays correct.

### N4. `split_long_lines` measures bytes but the spec talks in characters

chunker.rs:71 compares `line.len() <= MAX` and :75 `rest.len() > MAX`. `len()` is **bytes**.
The spec (§4) says "2000 chars" and "UTF-8 char boundaries". For ASCII they coincide, which is
why the existing test (`"x".repeat(500_000)`) never notices. For a minified bundle with non-ASCII
string literals — CJK, emoji, accented identifiers — a 2000-byte cut is 600-2000 characters, so
chunks come out smaller than specified and the "≤2000-char pseudo-line" invariant is false.
The `is_char_boundary` walk-back is correct and prevents a panic, so this is a spec-conformance
bug, not a crash. Decide which unit you mean and make the constant match; if bytes are intended
(they are the right unit for a token budget), say so in §4.

### N5. Mixed absolute and relative paths in one index

`walkdir` yields paths relative to the argument, so `index sub` stores `sub/deep.txt` while
`index /abs/dir` stores `/abs/dir/out.txt`. Both land in the same DB with no normalization.
Reproduced: one index containing `sub/deep.txt` and `/tmp/tmp.KRe4EKOnYA/out.txt` side by side.
This is H3 generalized — it is not only `drop` that breaks, it is `--path` filtering, the
incremental skip check, and any future "is this file already indexed" logic. Normalize to
canonical absolute paths at the single insert point in `cmd_index`, and the rest follows.

### N6. `index` accepts paths outside the root without comment

`egr index /some/other/place` happily indexes files outside `<root>`, storing them in
`<root>/egr/`. Nothing forbids it and nothing warns. It may be intentional (the spec advertises
"works on any path"), but it means the index is not a description of the root, which undermines
`status` and any future prune-by-root logic (H2). Either document it as supported or reject it.

### N7. `--force` deletes the index directory before validating anything else

main.rs:94–99 calls `remove_dir_all(root.join("egr"))` as the first action. If the subsequent
walk or embed fails, the user is left with no index at all rather than the old one. `--force`
should build into a temp directory and swap, or at minimum be documented as destructive-first.
This is the §12.1 question ("does `--force` handle a half-deleted index dir") and the answer is
that it *creates* that state on any failure.

### N8. `insert_chunks` and `delete_path` are not idempotent as a pair

`cmd_index` calls `st.delete_path(...)` then `insert_chunks(...)` as two separate transactions
(main.rs:149, :171). A crash between them leaves the file's chunks deleted and not reinserted —
silent data loss for that file, with no marker that it happened. Wrap the per-file delete+insert
in one transaction. This also matters for B2: a partially applied re-index is exactly the state
that produces a vector file that disagrees with the DB.

### N9. The stub embedder fills only half the vector, and the test uses dim 320

embedder.rs:45–54 does 4 blake3 rounds × 32 bytes = 128 values. At `STUB_DIM = 256`, dims
128–255 are never written and stay exactly 0.0. Confirmed on a real index file: `scales nonzero:
128 of 256`, and 128 dims dequantize to a constant. This is harmless for plumbing (the stub is
not semantic by design) but it means **half of every "vector" is a constant**, which weakens the
roundtrip test further and would make any future recall measurement on the stub misleading.
Note also that `embedder::tests::deterministic_and_normalized` uses dim **320**, not 256 — so the
test exercises a configuration the binary never uses. Use `STUB_DIM` in the test.

### N10. `rrf` tie-breaking is arbitrary but stable

I checked whether equal fused scores produce unstable ordering across runs (a real problem for
agent reproducibility). They do not — `HashMap` iteration order varies, but the subsequent
`sort_by` on `f32` is stable in practice here and 5 consecutive runs gave identical order. So
this is **not** a finding, and I am recording it as checked-and-clean rather than leaving it
ambiguous. It is still worth adding an explicit secondary sort key (rowid) so the guarantee is
the code's, not the allocator's.

## Corrections to my first pass

- **M4 is worse than I said.** I wrote that skipped files are "counted in none of the reported
  figures". Verified: a directory containing `small.txt`, a 33 MB file, a NUL-containing binary,
  and a Latin-1 file reports `indexed: 1 files`. Three of four files vanished with no trace. The
  telemetry line is not undercounting, it is actively misleading — `total_files` is incremented
  *after* the read succeeds (main.rs:134), so it counts successes and calls them "files seen".
- **§2.5 is therefore violated outright, not partially.** "No silent successes" is the stated
  constraint; the current output is a silent *partial* success, which is the case the constraint
  exists to prevent.
- **L6 stands and is confirmed.** `is_indexable` reads 8 KB of the 33 MB file before the cap is
  consulted. On a tree of large binaries this is the dominant cost of an `index` run that
  indexes nothing.

## Revised priority

Unchanged at the top (B1, B2, B3), with N1 promoted into the blockers because a panic on a
plausible filesystem state is a worse failure than a wrong ranking:

1. **B1** — one-line dequant fix + negative-value roundtrip test.
2. **N1** — validate vector file length in `VectorIndex::open`; no panics in a CLI.
3. **B2** — rowid sidecar. This is the format decision; make it before any index format ships.
4. **B3** — `files` table for the incremental skip.
5. **N5/H3** — canonical absolute paths at the single insert point.
6. **N8** — one transaction per file, delete+insert together.
7. **H2** — prune vanished files.
8. **N3** — drop empty chunks.
9. **H4** — batch the rebuild, delete the dead first pass.
10. **M6** — `build_embedder(cfg)` before milestone 2.

And the cross-cutting one, which is a review comment rather than a ticket: **stop converting
errors to silence.** Every `.ok()`, `.flatten()`, and `let _ =` in the table above is a place
where the tool knows something went wrong and chooses not to say so. For a tool whose §2.5
constraint is literally "no silent successes", that habit is the deepest defect in the codebase.
