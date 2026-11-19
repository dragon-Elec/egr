# SUPERSEDED — do not cite these files

`hs1-per-query.tsv` and `embedder-per-query.tsv` (the v1 sweep) are **invalid
and must not be used**. They are kept only so a future lane can see what went
wrong.

## The bug (harness, not model)

`probe/queries.tsv` column 4 may hold SEVERAL acceptable answers separated by
`|` (`bundle.min.js|lib/retry.rs`, `dmesg.log|syslog.log`);
`probe/run.sh` splits on `|` and accepts any. The v1 sweep
(`sweep2.py`) compared the raw joined string against a single filename, so
those two rows scored `rank=0` in BOTH arms — a harness error that looks
exactly like a retrieval failure.

Symptom that exposed it: the only two rows differing between v1 and v2 were
the only two rows containing `|`. `sweep3.py` splits the alternatives and is
the harness behind `hs1-v2.tsv` / `embedder-v2.tsv`, which are the numbers to
cite.

Determinism check on the affected query (idx 46, "Out of memory: Killed
process"): **10/10 runs rank 1 in both arms.** So v1's rank-0 was never a
model behaviour.
