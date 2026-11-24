# REPORT — T5 (`egr verify`) and T6 (`status --check`)

Harness round 2, 2026-11-24. Written against `docs/DISPATCH.md` v2. Numbers below
are from this box (`i5-12400F`, 6 threads, `cargo test --release` under
`bench/tools/sentinel.py`, `ORT_DYLIB_PATH` unset).

## 1. What landed, one line per commit

| commit | what |
|---|---|
| `560e411` | **T6** `egr status --check`: per-file staleness counts (fresh/changed/deleted/unknown) + the non-fresh paths; `stale` object in `--json`. |
| `a0117a5` | cap-forced split: the clap surface (`Cli`, `Cmd`) moved out of `src/main.rs` into `src/cli.rs`, pure move. |
| `2f5dc8d` | **T5** `egr verify PATH:LINE --quote "…"`: quote-vs-live-bytes, `{found, byte_offset, line, crlf, stale}`. |
| `eabaa87` | docs: `AGENTS.md` + `SPEC.md` §9.11 record both as shipped, and the file sizes are corrected. |

`a0117a5` is not optional bookkeeping: adding T6's flag and T5's subcommand took
`src/main.rs` to **36,104 B**, over the 35,840 B cap. AGENTS.md says split at a
seam rather than shave, so the clap definitions moved verbatim (doc comments are
the `--help` text, so nothing was reworded; `Cli`'s fields became `pub(crate)`
because a private field of a struct in another module is not visible to the
crate root). `main.rs` → **22,337 B**, `cli.rs` → **14,321 B**, `egr --help`
byte-identical.

## 2. The measurements

**T6 — `status --check`.** Stub backend, `/tmp/egr-t6` (one 2-line file),
indexed then perturbed:

```
indexed, untouched      stale:{files:1,fresh:1,changed:0,deleted:0,unknown:0,paths:[]}
appended to a.txt       stale:{files:1,fresh:0,changed:1,…,paths:[{…a.txt,"changed"}]}
rm a.txt                stale:{files:1,fresh:0,changed:0,deleted:1,…,paths:[{…a.txt,"deleted"}]}
never-indexed root      {"root":…,"indexed":false,…}   exit 0, <root> still empty
```

Constraint 7 is a test, not a claim: after `status --check` on a directory with
no index, `ls -la /tmp/egr-t6b` shows **no `egr/` directory** — the command
opens with `Store::open_existing` and never calls `Store::open`. An unindexed
root answers `indexed:false` rather than refusing; `search`, not `status`, is
the command that must fail there.

**T5 — `egr verify`.** `/tmp/egr-v`, a CRLF file indexed first:

```
quote on line 2, indexed, fresh     {"found":true,"byte_offset":16,"line":2,"crlf":true,"stale":"fresh"}
same via absolute path              identical
file edited after indexing          … "stale":"changed"
citation line 99 (file has 3)       {"found":false,"byte_offset":null,"line":null,…,"stale":"fresh"}
                                    + stderr: "a.txt:99 is past EOF (file has 3 newlines)"
quote not present                   {"found":false,"byte_offset":null,"line":null,…,"stale":"fresh"}
file deleted                        {"found":false,…,"crlf":false,"stale":"deleted"}   exit 0
"src/x.rs" (no colon)               {"error":{…,"hint":"fix the arguments; see `egr --help`"}}   exit 2
```

Cost: **20 runs in 61 ms** on `src/freshness.rs` (≈3 ms each, of which most is
process start — the same order as `status`).

Design points that are choices, not accidents: the offset is a **byte** offset
into the live file; `line` is where the quote actually starts, not the line that
was asked for; `crlf` is a fact about the **file** (a citation taken from a CRLF
file and re-checked against an LF one has shifted every line after the first);
a **deleted file is a result at exit 0**, not a failure — only an unreadable
file errors, because a failed read says nothing about the citation's truth. An
empty `--quote` never matches at offset 0 (that would assert a citation that was
never checked).

## 3. Suite

```
263 passed, 0 failed, 3 ignored   (bin; was 258, +5 for verify's verdict tests)
34 passed, 0 failed               (integration: 2+2+4+10+13+3)
0 warnings                       (`cargo build --release` and `cargo test`)
```

Sentinel note, honestly: both runs printed one `BREACH (system RAM available
… < floor 2560 MB)` that **cleared on its own** (9 s and 2 s) and did **not**
kill the child. The test binary's ~2.0 GB on a ~4.1 GB-available box is the
known band from AGENTS.md, not a new defect. Exit code 0, no intervention.

## 4. What I could not do

- **T6 has no `indexed_at`.** SPEC §9.11 phrased the item as "`indexed_at` + warn
  when the tree moved on". I did not add a timestamp: `files.mtime` is already
  the per-file "when we last saw this", and a second clock could disagree with
  it. If a caller needs "when did the last index run finish", that is a
  different field and a deliberate addition — say the word and it is one
  `meta` row.
- **`egr verify` does not yet validate the indexed `search` path** (a hit could
  be re-checked before it is emitted). That halves the same backlog item and was
  out of scope here; it is written down in AGENTS.md rather than dropped.
- **No concurrency gate test for `stale`.** `status --check` inherits
  `freshness::StatCache`'s unit tests (mtime/size/deleted/unknown/symlink loop),
  and my added tests cover the CLI wiring only. A file mutated *during* the scan
  is reported once per run by design (the memo is the definition).
