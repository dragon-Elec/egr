# Window locator probe — does a 4-window static locator change `quick`'s rerank?

**REPLICA NUMBERS, NOT SHIPPED-PATH NUMBERS.** `egr quick` shows the f2llm
judge only the first 110 words of each candidate (`slice_words`,
`src/quick/mod.rs:447`). Windowing does not exist in the binary, so this
directory re-implements the candidate pipeline in Python and never drives the
real binary. Arm A *is* the shipped rerank unit and is gated against the
committed probe baseline (§1: 50/50 exact); Arm B measures a change that is not
shipped. Attribute every number to the replica.

## Verdict

**Windowing does not change the ranking. Do not build it as specified.**

- Ranks changed on **5 of 50 queries**: 3 improved,
  2 worsened, 43 unchanged. Paired sign test
  **p = 1.00** — indistinguishable from a coin flip.
- top1 0.646 → 0.667 (31→32 of 48); **top3 fell** 0.812 → 0.792 (39→38); rec@10 flat at 0.979;
  MRR 0.7513 → 0.7594. All inside noise at n=48.
- The premise barely applies to this corpus: **only 9 of 50 queries have an expected chunk longer than 110 words**, and just 4 of the 16
  relevant long chunks actually have their answer line past word 110.
- **A perfect locator does not rescue it.** Arm C judges every window with
  f2llm and keeps the best: 1 improved vs 3 worsened (p = 0.62), MRR 0.7513 → 0.7492.
  So the null result is not the locator's fault — windowing itself buys nothing
  on this corpus.

### The one real opportunity, and why it still did not pay

The mechanism does fire. `idx40` (`which peripheral kept dropping and coming
back`) has its answer at **word offset 158 of 167**; the locator correctly
picked window 1 and potion scored it 0.104 vs window 0's 0.034. But f2llm
scored that window **0.0665 against window 0's 0.0769** — the judge preferred
the window without the answer. Same story in `idx42` and `idx48`. The static
keyword-bag locator and the trained retrieval judge disagree about which
fragment is good, and when they disagree the judge's view is the one that
decides the rank.

## 1. The validation gate (mandatory, passed)

Arm A must reproduce the committed f2llm probe ranks before any Arm B number
means anything. Reference: `bench/ettin-reranker/results/eval-gate/ranks_f2llm_probe.json`
— the f2llm baseline over these same 50 queries and these same candidate pools.

| | value |
|---|---|
| queries compared | 50 |
| **exact best_rank match** | **50/50** |
| mismatches | 0 |

**PASS — 50/50 bit-exact.** Arm A is the shipped rerank unit, reproduced.

Three independent fidelity checks back the replica up:

- **Chunker:** the Python replica of `src/chunker.rs` (line window,
  60-line target / 120-line max, 2000-char cap, brace snapping, N3
  whitespace drop) yields **50/50 chunks byte-identical** to the committed
  `probe_chunks.json`.
- **Candidate pools:** rebuilding chunks and pools from `probe/corpus` with the
  potion static leg plus a transient porter-FTS5 BM25 leg gives **unions
  identical to the committed pools on 50/50 queries**, including `rel_in_union`.
  Routing is shape-based, not stratum-based: 18 of the 50 queries are
  identifier-shaped and take the 15/10 plan; the other 32 — including 6 the TSV
  labels `lexical`, e.g. `kubectl rollout status` — take 25/0 and get no BM25
  leg. That is `src/quick/route.rs`'s rule, and the replica matches the
  committed pools precisely because it follows it.
- **Static model:** the numpy table-lookup reimplementation (needed because ORT
  refuses to expose per-token tensors) matches ORT's own pooled output at
  **cosine 1.000000000, maxabs 1.19e-07** (`potion_static.py`, re-runnable).
  Tokenizer truncation is explicitly disabled — the shipped config caps at 512
  tokens and would have hidden most of the long windows.

## 2. The three arms

| arm | what the f2llm judge reads |
|---|---|
| **A — today** | `slice_words(body, 110)`: the chunk's first 110 words |
| **B — proposed** | 4 overlapping 110-word windows (offsets 0/90/180/270); potion scores each; the judge reads the argmax window |
| **C — oracle ceiling** | judge every window with f2llm, keep the best. Not a proposal — the upper bound on what windowing could do |

Chunks of ≤110 words yield exactly one window, which *is* Arm A's string, so
A and B coincide there by construction, not by luck. The rank rule is the
committed gate's: best rank of any expected-file candidate in the reranked
order.

## 3. Metrics over the probe stratum

Denominator is **scored** queries, 48 of 50. Two (idx18, idx19) have no
expected file in the candidate union — a candidate-recall miss no rerank change
can fix. They are excluded and counted, never folded into the denominator as a
loss.

| arm | scored | top1 | top3 | rec@10 | MRR | rec@10 Wilson95 |
|---|---|---|---|---|---|---|
| **A — today (110-word slice)** | 48/50 | 0.646 | 0.812 | 0.979 | 0.7513 | [0.891, 0.996] |
| **B — windowed locator** | 48/50 | 0.667 | 0.792 | 0.979 | 0.7594 | [0.891, 0.996] |
| C — oracle window ceiling | 48/50 | 0.646 | 0.812 | 0.979 | 0.7492 | [0.891, 0.996] |

### Per stratum

| stratum | n | A top1 | B top1 | A top3 | B top3 | A rec@10 | B rec@10 | A MRR | B MRR |
|---|---|---|---|---|---|---|---|---|---|
| lexical | 24 | 0.875 | 0.917 | 1.000 | 1.000 | 1.000 | 1.000 | 0.9306 | 0.9514 |
| semantic | 24 | 0.417 | 0.417 | 0.625 | 0.583 | 0.958 | 0.958 | 0.5720 | 0.5674 |

### Per stratum × category

| stratum/category | n | A top1 | B top1 | A MRR | B MRR |
|---|---|---|---|---|---|
| lexical/code | 9 | 1.000 | 1.000 | 1.0000 | 1.0000 |
| lexical/logs | 5 | 0.800 | 0.800 | 0.8667 | 0.8667 |
| lexical/minified | 1 | 1.000 | 1.000 | 1.0000 | 1.0000 |
| lexical/prose | 9 | 0.778 | 0.889 | 0.8889 | 0.9444 |
| semantic/code | 8 | 0.500 | 0.500 | 0.6750 | 0.6750 |
| semantic/logs | 7 | 0.571 | 0.571 | 0.6952 | 0.6488 |
| semantic/minified | 2 | 0.000 | 0.000 | 0.1181 | 0.1181 |
| semantic/prose | 7 | 0.286 | 0.286 | 0.4606 | 0.4916 |

## 4. Head-to-head (paired)

`better` requires both arms to rank the query. A query unranked in one arm is
counted in its own column, never as an implicit win — otherwise a change could
profit from losing the answer.

| comparison | improved | worsened | unchanged | one side unranked | discordant | sign test p |
|---|---|---|---|---|---|---|
| **B vs A — the proposal** | 3 | 2 | 43 | 2 | 5 | 1.000 |
| C vs A — oracle vs today | 1 | 3 | 44 | 2 | 4 | 0.625 |
| C vs B — cost of an imperfect locator | 1 | 4 | 43 | 2 | 5 | 0.375 |

Every query whose rank moved in any arm:

| idx | stratum/cat | query | A | B | C | relevant chunk words |
|---|---|---|---|---|---|---|
| 1 | semantic/code | keeping a session alive without asking the person to sign in again | 2 | 2 | 3 | 69 |
| 7 | semantic/prose | shrinking a numeric list while its separations stay meaningful | 3 | 2 | 2 | 105 |
| 13 | semantic/prose | numbers showing processor load over time | 5 | 4 | 5 | 5 |
| 14 | semantic/logs | record of a meltdown with clocks on every line | 5 | 8 | 8 | 71/21 |
| 38 | lexical/prose | on-call incident severity | 2 | 1 | 2 | 57 |
| 40 | semantic/logs | which peripheral kept dropping and coming back | 6 | 6 | 7 | 262/167 |
| 41 | semantic/logs | the machine punished a heavy compilation by terminating it | 2 | 4 | 2 | 167/262 |

## 5. The decision-relevant number

Chunk sizes on this corpus: **p50 36 words, p95 167, and only 3 of 50 chunks
exceed the 110-word slice** — the slice is a no-op for 94% of the corpus.

A distinction that matters: 43 of 50 queries have *some* long candidate, but a
long **distractor** can only affect the result by being demoted, which is not the
goal. Only a long **answer** is text the judge is provably truncating, so that is
the row to read.

| measure | count |
|---|---|
| queries with ≥1 candidate longer than 110 words | 43/50 |
| queries where the locator picked a non-zero window | 34/50 |
| candidates whose window changed | 54 |
| **queries whose RELEVANT chunk exceeds 110 words** | **9/50** |
| relevant long chunks examined | 16 |
| …whose **answer line starts past word 110** | 4 |
| …whose answer line is inside the first 110 words | 6 |
| …with no findable lexical anchor | 6 |
| …past-slice answers where the locator raised f2llm's score | 1 |
| …past-slice answers where even the f2llm oracle raised it | 1 |

Two numbers carry the decision. **9 of 50** queries have an expected chunk over
110 words, and of the 16 such chunks only **4** actually keep their answer past the slice
— and those 4 chunks belong to only **4 distinct queries** (idx 40, 42, 46, 48), all of
them kernel/ssh log queries. Of those, 3 are already at rank 1 before any windowing.
The headroom the change needs does not exist here.

### Per-chunk mechanism detail

| idx | target | words | answer@words | potion pick | f2llm oracle pick | f2llm per window | A/B/C rank |
|---|---|---|---|---|---|---|---|
| 40 | dmesg.log | 262 | — | 0 | 0 | [-0.0693, -0.1322, -0.0856] | 6/6/7 |
| 40 | dmesg.log | 167 | 158–167 | 1 | 0 | [0.0769, 0.0665] | 6/6/7 |
| 41 | dmesg.log | 262 | — | 0 | 2 | [-0.0103, -0.0114, 0.0193] | 2/4/2 |
| 41 | dmesg.log | 167 | 35–45 | 1 | 0 | [0.1789, 0.1283] | 2/4/2 |
| 42 | dmesg.log | 262 | — | 1 | 1 | [0.1812, 0.1898, 0.1756] | 1/1/1 |
| 42 | dmesg.log | 167 | 128–139 | 1 | 0 | [0.3193, 0.2631] | 1/1/1 |
| 43 | syslog.log | 247 | 55–71 | 2 | 2 | [0.2331, 0.2246, 0.2736] | 1/1/1 |
| 45 | dmesg.log | 167 | 87–98 | 1 | 1 | [0.2707, 0.3156] | 1/1/1 |
| 46 | dmesg.log | 262 | — | 0 | 0 | [0.1942, 0.0392, 0.085] | 1/1/1 |
| 46 | dmesg.log | 167 | 22–35 | 0 | 0 | [0.3535, 0.1968] | 1/1/1 |
| 46 | syslog.log | 247 | 123–138 | 1 | 1 | [0.1134, 0.244, 0.1659] | 1/1/1 |
| 47 | syslog.log | 247 | 55–71 | 0 | 0 | [0.3714, 0.3434, 0.1386] | 1/1/1 |
| 48 | dmesg.log | 262 | — | 1 | 0 | [0.2832, 0.2631, 0.238] | 1/1/1 |
| 48 | dmesg.log | 167 | 139–148 | 1 | 0 | [0.2707, 0.2377] | 1/1/1 |
| 49 | dmesg.log | 262 | — | 2 | 2 | [0.0438, 0.051, 0.088] | 3/3/3 |
| 49 | dmesg.log | 167 | 59–63 | 0 | 0 | [0.1519, 0.0406] | 3/3/3 |

The locator agrees with f2llm's own best window on **10 of 16**
relevant long chunks, but its pick scored **lower** than window 0 in f2llm's
eyes on **5** of them. On the
chunks that actually matter — the answer past the slice — the locator raised
f2llm's score on **1 of
4**, and a *perfect* selector managed the same
**1 of 4**.
That is the crux: even when the window provably contains the answer, f2llm
often scores a bare 110-word fragment of log lines *worse* than the whole
chunk. The judge is not merely under-informed by the slice — on this text a
shorter window can actively hurt its score.

## 6. Latency (measured, not estimated)

Wall time over 50 queries, one f2llm session per process, intra_op 6, candidate
unions of 15–25, `env -u ORT_DYLIB_PATH`.

| stage | total | per query | vs Arm A |
|---|---|---|---|
| Arm A judge loop | 72.11 s | 1442.3 ms | — |
| Arm B judge loop | 73.22 s | 1464.5 ms | 1.02× |
| potion locator (4 windows × candidates) | 0.16 s | 3.2 ms | 0.00× |
| Arm C judge loop (oracle) | 94.95 s | 1898.9 ms | 1.32× |

The locator itself is essentially free — **3.2 ms/query** — because it is a
numpy table gather (16 MB, no ORT session, no graph). The cost sits on the judge
side: Arm B buys +2% judge time for
nothing, and the oracle Arm C +32%. Even
a free locator is not worth a judge pass that changes no rank.

Both arms run two f2llm passes per query (query vector, then candidates), which
is why per-query time is ~1.5 s; a production change would share the query
vector. Read the *delta* between arms, not the absolute.

## 7. What this does and does not show

**Shows:** on the 48-query probe stratum, replacing the 110-word slice with a
potion-located window changes 5 ranks (3 up, 2 down, p = 1.00) and
lowers top3. An oracle window selector does not help either. The corpus holds
only 9 queries whose answer
chunk exceeds the slice, and those answers are already at rank 1 in the
majority.

**Does not show:** that windowing cannot help a corpus of genuinely long
documents. This probe corpus is a precision instrument: p50 chunk 36 words, p95
167. A document-retrieval corpus with 2000-word chunks is a different regime.
If windowing is revisited, gate it on a measured predicate — the chunk is long
*and* the answer sits past the slice — rather than applying it to every
candidate, and check that the judge actually prefers the located window before
trusting the locator.

**Caveat, stated rather than hidden:** the answer-position column above comes
from matching a hand-picked lexical anchor per query, so 6 of the 16
relevant long chunks have no position recorded (the anchor line was not in
that chunk). It is enough to establish that the headroom is small; it is not a
full ground-truth answer map.

## 8. Reproduce

```bash
cd bench/window-locator
env -u ORT_DYLIB_PATH python3 potion_static.py       # artifact gate: numpy == ORT
env -u ORT_DYLIB_PATH python3 make_pools.py --pools committed --out results/pools_committed.json
env -u ORT_DYLIB_PATH python3 make_pools.py --pools replica   --out results/pools_replica_porter.json
env -u ORT_DYLIB_PATH python3 run_arms.py --pools results/pools_committed.json --out results/arms_committed.json
env -u ORT_DYLIB_PATH python3 verify_mechanism.py
env -u ORT_DYLIB_PATH python3 report.py      # gate check + metrics.json
env -u ORT_DYLIB_PATH python3 render_report.py
```

`--pools committed` reuses the exact chunk bodies and unions behind the
committed f2llm ranks; that is what makes the gate exact. `--pools replica`
rebuilds them from `probe/corpus` and is the fidelity check. `run_arms.py
--limit 1` is the dry run.

Files: `egr_chunker.py` (chunker replica), `pipeline.py` (route + static leg +
FTS leg + union), `potion_static.py` (table-lookup potion + ONNX parity),
`judge_f2llm.py` (judge), `run_arms.py` (three arms), `verify_mechanism.py`
(per-chunk window/answer geometry), `metrics.py`, `report.py`,
`render_report.py`.

