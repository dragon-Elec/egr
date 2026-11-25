#!/usr/bin/env python3
"""Probe-corpus gate for the Python `quick` lane.

Runs every row of `probe/queries.tsv` through BOTH
`python -m pyegr quick ... --json` and the Rust oracle, then reports:

* per-query rank parity (the lane's real gate);
* found@10 / top1 / top3 for each side, over the SCORED denominator
  (a query whose expected file never appears is a candidate-set miss, named
  and excluded — the committed definition in `bench/window-locator/metrics.py`);
* the banked baseline `45/48 found@10, 36/48 top1` for context.

Why the oracle is the reference and not `bench/window-locator-hs1/arms.json`:
that file's arm A was scored over a FROZEN pool built by a Python replica of
the potion static leg (`pools.json`), not by the binary. On this corpus the
replica's pool for idx 18 excludes `lib/retry.rs`, while both the oracle and
this lane rank it 3rd — so the replica denominator is 48 and the binary's is
49. A replica number is labelled as one here (AGENTS.md).

Run:  EGR_SOCKET=/tmp/opencode/qw/d.sock python3 bench/quick-wire/probe_gate.py
Env:  EGR_BIN overrides the oracle path.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
QUERIES = ROOT / "probe" / "queries.tsv"
CORPUS = ROOT / "probe" / "corpus"
OUT = HERE / "probe_gate.json"
ORACLE = os.environ.get(
    "EGR_BIN", "/media/ray/data/maintainance/basic-RE/egr/target/release/egr"
)
SOCKET = os.environ.get("EGR_SOCKET", "/tmp/opencode/qw/d.sock")

#: Larger than the union cap (40), so a rank in 11..40 is distinguishable from
#: "never a candidate".
K = 40
#: The committed baseline (label: replica pool, n=48).
BANKED = {"found@10": "45/48", "top1": "36/48"}


def rows() -> list[tuple[int, str, str, list[str]]]:
    out: list[tuple[int, str, str, list[str]]] = []
    for line in QUERIES.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 4:
            stratum, _category, query, expect = parts
        elif len(parts) == 3:
            stratum, query, expect = parts
        else:
            raise SystemExit(f"bad row: {line!r}")
        out.append((len(out), query, stratum, expect.split("|")))
    return out


def run(argv: list[str]) -> tuple[list[dict[str, object]], str, int]:
    env = dict(os.environ)
    env["EGR_SOCKET"] = SOCKET
    proc = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        return [], (proc.stderr or proc.stdout).strip(), proc.returncode
    return json.loads(proc.stdout).get("results", []), proc.stderr.strip(), 0


def best_rank(results: list[dict[str, object]], targets: list[str]) -> int | None:
    best: int | None = None
    for row in results:
        path = str(row.get("path", ""))
        rank = int(row["rank"])  # type: ignore[arg-type]
        if any(path.endswith(t) for t in targets) and (best is None or rank < best):
            best = rank
    return best


def counts(records: list[dict[str, object]], key: str) -> dict[str, str]:
    scored = [r[key] for r in records if r[key] is not None]
    n = len(scored)
    ranks: list[int] = [int(r) for r in scored]  # type: ignore[arg-type]
    return {
        "n_scored": str(n),
        "top1": f"{sum(1 for r in ranks if r == 1)}/{n}",
        "top3": f"{sum(1 for r in ranks if r <= 3)}/{n}",
        "found@10": f"{sum(1 for r in ranks if r <= 10)}/{n}",
    }


def main() -> int:
    records = []
    for idx, query, stratum, targets in rows():
        mine, mine_err, mine_code = run(
            [sys.executable, "-m", "pyegr", "quick", query, str(CORPUS), "--json", "--k", str(K)]
        )
        theirs, oracle_err, oracle_code = run(
            [ORACLE, "quick", query, str(CORPUS), "--json", "--k", str(K)]
        )
        mine_rank = best_rank(mine, targets) if mine_code == 0 else None
        oracle_rank = best_rank(theirs, targets) if oracle_code == 0 else None
        mine_top10 = [str(r["path"]).rsplit("probe/corpus/", 1)[-1] for r in mine[:10]]
        oracle_top10 = [str(r["path"]).rsplit("probe/corpus/", 1)[-1] for r in theirs[:10]]
        rec = {
            "idx": idx,
            "query": query,
            "stratum": stratum,
            "targets": targets,
            "mine_rank": mine_rank,
            "oracle_rank": oracle_rank,
            "same": mine_rank == oracle_rank,
            "mine_top10": mine_top10,
            "oracle_top10": oracle_top10,
            "error": mine_err or oracle_err or None,
            "exit": {"mine": mine_code, "oracle": oracle_code},
        }
        records.append(rec)
        flag = "OK" if rec["same"] else f"DIFF mine={mine_rank} oracle={oracle_rank}"
        print(f"{idx:2d} {flag} {query[:52]}", flush=True)

    mismatched = [r["idx"] for r in records if not r["same"]]
    summary = {
        "k": K,
        "socket": SOCKET,
        "oracle": ORACLE,
        "n_total": len(records),
        "mine": counts(records, "mine_rank"),
        "oracle": counts(records, "oracle_rank"),
        "banked_replica": BANKED,
        "rank_mismatches": mismatched,
        "top10_mismatches": [
            r["idx"] for r in records if r["mine_top10"] != r["oracle_top10"]
        ],
    }
    OUT.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))
    return 0 if not mismatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
