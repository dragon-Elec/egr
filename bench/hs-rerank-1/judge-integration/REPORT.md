# hs1 as `egr quick`'s stage-2 judge — integration measurement (2026-11-19)

**Numbers to cite are in `hs1-v2.tsv` / `embedder-v2.tsv`.** The `-per-query.tsv`
files are the superseded v1 sweep — see `SUPERSEDED.md`.

Binary: `/tmp/opencode/egr-hs1-target/release/egr` (this lane's build,
`CARGO_BUILD_JOBS=1`, `CARGO_INCREMENTAL=0`, `env -u ORT_DYLIB_PATH`).
Box: i5-12400F, 6C/12T, ~2.8-3.0 GB available throughout, desktop running.
Harness: `sweep3.py` — one real `egr quick --json` subprocess per query,
`--k 10`, `EGR_NO_DAEMON=1`, `EGR_QUIET=1`, peak RSS from
`/usr/bin/time -f %M` (VmHWM). Corpus `probe/corpus`, 50 queries from
`probe/queries.tsv`, `|`-separated ground-truth alternatives honoured
(`probe/run.sh`'s own rule).

## Retrieval quality — the two arms, same harness

| arm | n | top1 | top3 | found@10 | MRR |
|---|---:|---:|---:|---:|---:|
| **hs1** (cross-encoder logit) | 50 | **36/50** | **40/50** | 45/50 | **0.7770** |
| **embedder** (f2llm cosine) | 50 | 30/50 | 38/50 | **48/50** | 0.7134 |

By stratum:

| arm | stratum | n | top1 | top3 | found@10 | MRR |
|---|---|---:|---:|---:|---:|---:|
| hs1 | lexical | 24 | **24/24** | **24/24** | 24/24 | **1.0000** |
| hs1 | semantic | 26 | 12/26 | 16/26 | 21/26 | 0.5712 |
| embedder | lexical | 24 | 21/24 | 23/24 | 24/24 | 0.9201 |
| embedder | semantic | 26 | 9/26 | 15/26 | **24/26** | 0.5226 |

**hs1 wins ordering; it LOSES recall.** 45 vs 48 found@10: it buries two
documents that f2llm surfaces. Do not quote top1 without this.

Top-3 flips (hs1 vs f2llm): **4 fixes / 2 breaks**.
- FIX idx2 semantic 4→1, idx8 4→2, idx13 4→1, idx49 lexical 4→1
- BREAK idx41 semantic 2→8, idx42 semantic 1→6

Relationship to the earlier 36/40/0.8133 figure: **top1 and top3 match it
exactly (36/40)** on this n=50 run; MRR differs (0.7770 vs 0.8133) because the
earlier gate was the 48-query probe *stratum* on a different pool, not this
50-query run through the real CLI. The f2llm comparison there was 31/39/.7513
against **30/38/.7134** here — same direction, different harness, so compare
arms WITHIN a row of this table, never across reports.

## Latency — the honest split (median over 50 cold invocations)

**Both columns were measured with `EGR_NO_DAEMON=1`.** That was necessary for a
like-for-like comparison of the two arms, but it makes neither column the
shipped default: `--judge embedder` normally finds or spawns a daemon and
therefore does NOT pay its 476 ms load. Read these as isolation measurements;
the warm-daemon table below is what a user actually experiences.

| stage | hs1 | embedder |
|---|---:|---:|
| judge load | **819 ms** | 476 ms |
| judge scoring (≤28 slices) | **800 ms** | 1497 ms |
| **total `quick`** | **1742 ms** | 2094 ms |
| max total | 2708 ms | 3550 ms |

In isolation hs1 is faster, because a cross-encoder scores 28 pairs in one shot
where the embedder must embed 29 texts and then do 29 dot products. Half the
hs1 number is load: **each `quick` call pays one hs1 model load** (no daemon
serves a cross-encoder — see the integration commit).

### Warm daemon — the real default (my own runs, 5 queries, 2026-11-19)

| arm | total | what stays resident after the run |
|---|---:|---|
| `--judge embedder` (daemon warm) | **1.56 s** median | daemon 378 MB fresh → **630 MB** after 6 requests (ORT arena high-water) |
| `--judge hs1` (in-process) | **1.77 s** median | **nothing** — the model dies with the process |

Once the daemon exists the ordering above reverses: the embedder arm is **~0.2 s
faster** and keeps a several-hundred-MB process alive between runs. Neither
dominates. The earlier "hs1 is faster end-to-end" reading was an artifact of
daemon-less measurement on both sides and is retracted here.

## Peak RSS — the RAM objection is DEAD

| arm | median | min | max |
|---|---:|---:|---:|
| hs1 | **568 MB** | 567 | 595 |
| embedder (f2llm) | 527 MB | 433 | 604 |

**Marginal cost of hs1 over the f2llm judge: ~+41 MB median** (and the hs1
column is the *tighter* distribution). **This supersedes the earlier
projection of +400–550 MB** derived from the Python probe and the standalone
Rust probe. The reason is visible in the split: the 160 MB external-data blob
is mmap'd and only the touched token rows become resident, so the session's
anonymous heap carries the graph and KV state, not the weights. The Python
figure counted an interpreter plus numpy buffers; the standalone probe ran
one session with no potion leg to share the ORT runtime with.
**The 400-550 MB objection to hs1 does not survive measurement in the shipped
path.**

CAVEAT, required because the table above is `EGR_NO_DAEMON=1` on BOTH arms: the
f2llm column is a *client* figure and misses the daemon that the default path
leaves running (**378 MB fresh, 630 MB after 6 requests** on this box). The
honest total for `--judge embedder` is client + daemon, and on that accounting
hs1 is the cheaper arm to keep loaded while being ~0.2 s slower per call. The
+41 MB delta is real for the transient heap; do not read it as the whole
memory story.

## Selection vs ranking: a real finding (idx 9 / 17 / 19 / 40)

Five queries miss the top-10 under hs1. Three of them (`idx 9 deploy.sh`,
`idx 40 dmesg.log`, `idx 17 bundle.min.js`) are **not selection failures** —
at `--static-depth 200 --union-cap 200 --k 200` the document IS in the union
and the judge ranks it 20 / 15 / 23. That is ranking, at the far tail.

`idx 19` ("how is the amount of everything added up", expect
`bundle.min.js`) is the interesting one: **absent at every union cap**, and at
`--static-depth 25` absent while `--static-depth 60` puts it at rank 5. So
this one IS eliminated by candidate selection: the static leg's default depth
for a natural-language query (25 of 50 chunks in this corpus) does not include
it, and the BM25 leg (quota 0 for NL queries) cannot rescue it.

**The union boundary is razor-thin on this corpus**: 25 of 50 chunks is
exactly the NL static depth, i.e. the shortlist is half the corpus and one
document's absence is a depth boundary, not a semantic miss. That is a
`quick` candidate-selection finding, out of scope for this lane, and it is
identical for both judges — it cannot be attributed to hs1.
