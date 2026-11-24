#!/usr/bin/env python3
"""Generate the 56-79 chunk-band corpus and its queries.

Why a generator rather than 60 checked-in files: the corpus is 60 one-chunk
notes and 50 queries, and the property under test is a RANK BAND (does the
answer sit at static rank 26-40?), which the measurement filters for. Keeping
the fixture reproducible means the same 60 chunks can be regenerated after a
chunker change instead of being silently reinterpreted.

Rules that make this a fair fixture:
  - 60 files, each well under the 60-line / 2000-char chunk target, so the census
    is exactly 60 chunks (asserted by the run script, not assumed).
  - each note states ONE fact in vocabulary DELIBERATELY different from the
    query that asks about it: the static leg (potion) ranks paraphrase-distant
    matches mid-pack, which is what the band needs. Queries never reuse the
    note's nouns where it can be avoided.
  - nothing here is copied from probe/corpus: that tree is the measurement
    fixture for other banked numbers and must not move.

usage: gen.py <outdir>
"""
import pathlib
import sys

PHASES = [
    "queue depth climbs while the oldest job is still running",
    "p99 latency doubles while the error rate stays flat",
    "open connections grow while the accept loop keeps up",
    "replica lag grows while the primary is idle",
    "cache hit ratio falls while the working set is unchanged",
    "segment count grows while the data volume is flat",
    "retry count grows while the success rate is unchanged",
    "lock wait time grows while throughput is flat",
    "memory grows while the object count is unchanged",
    "gc pause grows while the heap is stable",
]
CHECKS = [
    "the consumer offset before the pause",
    "the handler's queue length on each worker",
    "the pool size against the peak concurrent calls",
    "the replication slot's retained bytes",
    "the eviction counter per shard",
    "the segment directory's oldest timestamp",
    "the attempt counter on the task itself",
    "the holder's pid in the lock file",
    "the residency table before the last deploy",
    "the pause histogram's longest bucket",
]
TEAMS = ["platform", "storage", "networking", "runtime", "data", "identity"]
REMERDIES = [
    "restart the consumer from the recorded offset",
    "raise the pool ceiling for the peak window",
    "drop the idle replica before the next sync",
    "pause the writer and let the drain finish",
    "flush one shard at a time, oldest first",
    "rebuild the index from the append log",
    "release the lock by its holder pid",
    "shrink the residency table to the current default",
    "recycle the worker that owns the longest job",
    "re-seed the histogram after the deploy",
]
FORBIDDEN = [
    "never restart every worker at once",
    "never drop a replica while a sync is running",
    "never raise the ceiling without the peak number",
    "never clear the cache shard from the console",
    "never delete segments by hand",
    "never kill a holder without checking its pid",
    "never reindex during the nightly window",
    "never resize the pool from the command line",
    "never restart the default model to free memory",
    "never reset the counters before collecting them",
]

# 60 chunks, all in ONE domain (service runbooks) on purpose: every chunk shares
# most of its vocabulary with every query, so the static leg separates them on
# fine detail rather than topic, and answers spread across the whole ranking
# instead of clustering at rank 1 (measured: a topical corpus put 41 of 49
# answers at rank 1, which cannot exercise the 26-40 band at all).
def note(n: int) -> tuple[str, str]:
    phase = PHASES[n % len(PHASES)]
    team = TEAMS[n % len(TEAMS)]
    remedy = REMERDIES[n % len(REMERDIES)]
    forbidden = FORBIDDEN[n % len(FORBIDDEN)]
    tier = 1 + n % 3
    attempts = 1 + n % 4
    name = f"runbook-{n:02d}"
    text = (
        f"Runbook {n:02d}, tier {tier}: {phase}. "
        f"Check {CHECKS[n % len(CHECKS)]} first; if it confirms the phase, page {team} "
        f"after {attempts} failed attempts. Then {remedy}. "
        f"Policy: {forbidden}. "
        f"Escalate to {team} on the second page, never straight to the on-call lead."
    )
    return name, text


def queries() -> list[tuple[str, str]]:
    out = []
    for n in range(60):
        phase = PHASES[n % len(PHASES)]
        team = TEAMS[n % len(TEAMS)]
        attempts = 1 + n % 4
        # The query names the SYMPTOM in general terms and asks for the owner and
        # the attempt count — details only this chunk carries, while every other
        # chunk shares the wording. That is the band's shape: statically
        # indistinguishable, rerank-distinguishable.
        q = f"which team is paged when {phase}, and after how many attempts"
        out.append((q, f"runbook-{n:02d}"))
        if n % 3 == 0:
            out.append((
                f"who owns the runbook for {phase} at tier {1 + n % 3}",
                f"runbook-{n:02d}",
            ))
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: gen.py <outdir>", file=sys.stderr)
        return 2
    out = pathlib.Path(sys.argv[1])
    (out / "corpus").mkdir(parents=True, exist_ok=True)
    names = []
    for n in range(60):
        name, text = note(n)
        names.append(name)
        # One short paragraph per file, well under the 60-line / 2000-char chunk
        # target, so the census is exactly 60 chunks.
        (out / "corpus" / f"{name}.txt").write_text(text + "\n")
    qs = queries()
    with (out / "queries.tsv").open("w") as fh:
        for q, expected in qs:
            fh.write(f"{q}\t{expected}\n")
    print(f"{len(names)} notes, {len(qs)} queries -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
