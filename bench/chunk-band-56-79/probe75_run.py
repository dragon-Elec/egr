#!/usr/bin/env python3
"""The 56-79 chunk band, measured on a REALISTIC corpus.

`probe/corpus` is the banked 50-query fixture and must not be modified, so it is
COPIED into `probe75/` and padded with 25 unrelated-but-plausible files, which
puts the census in the band (56-79 chunks) while keeping the queries and their
expected answers exactly as banked. That isolates ONE variable — corpus size —
instead of inventing a corpus whose answer ranks are chosen by the author.

Arms (same corpus, same queries, only the candidate pool changes):
  shallow : shipped route on a 56-79 chunk tree (static depth 25, union cap 28)
  deep    : the configuration the route selects at >= 80 chunks (40 / 40)

Reports found@10, top1 and MRR per arm, and the subset of queries whose answer
sits at static rank 26-40 — the only ones the depth difference can affect.

usage: probe75_run.py --bin <egr> [--corpus DIR] [--queries TSV]
"""
import argparse
import json
import pathlib
import subprocess
import sys


def quick(args, bin_path):
    p = subprocess.run([bin_path, "quick", *args, "--json", "--quiet"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"quick failed rc={p.returncode}: {p.stderr.strip()[:400]}")
    return json.loads(p.stdout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./target/release/egr")
    ap.add_argument("--corpus", default="bench/chunk-band-56-79/probe75")
    ap.add_argument("--queries", default="probe/queries.tsv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="bench/chunk-band-56-79/probe75.json")
    a = ap.parse_args()

    corpus = pathlib.Path(a.corpus).resolve()
    qs = []
    for line in pathlib.Path(a.queries).read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            raise SystemExit(f"bad queries.tsv row: {line!r}")
        qs.append((parts[0], parts[1], parts[2], parts[3]))
    if a.limit:
        qs = qs[: a.limit]

    n_files = len(list(corpus.rglob("*.*")))
    census = len(quick([qs[0][2], str(corpus), "--fast", "--k", "200",
                        "--static-depth", "200", "--union-cap", "200"], a.bin)["results"])
    print(f"census: {census} chunks over {n_files} files; {len(qs)} queries", flush=True)

    arms = {"shallow 25/28": [], "deep 40/40": ["--static-depth", "40", "--union-cap", "40"]}
    rows = []
    for stratum, cat, q, expected in qs:
        st = quick([q, str(corpus), "--fast", "--k", "200",
                    "--static-depth", "200", "--union-cap", "200"], a.bin)
        paths = [r["path"] for r in st["results"]]
        rank = next((i + 1 for i, p in enumerate(paths) if pathlib.Path(p).name == expected), None)
        rec = {"query": q, "stratum": stratum, "category": cat, "expected": expected,
               "static_rank": rank}
        for arm, extra in arms.items():
            doc = quick([q, str(corpus), "--k", str(a.k), *extra], a.bin)
            got = [pathlib.Path(r["path"]).name for r in doc["results"]]
            rec[arm] = {"found@10": expected in got,
                        "rank": got.index(expected) + 1 if expected in got else None,
                        "judge_ms": doc["timings_ms"]["judge"],
                        "pairs": doc["timings_ms"]["judge_pairs"]}
        rows.append(rec)
        st = "miss" if rec["static_rank"] is None else str(rec["static_rank"])
        print(f"static={st:>4} shallow={rec['shallow 25/28']['rank']} "
              f"deep={rec['deep 40/40']['rank']}  {q[:64]}", flush=True)

    def score(sel, arm):
        n = len(sel)
        if not n:
            return {"n": 0}
        return {
            "n": n,
            "found@10": sum(1 for r in sel if r[arm]["found@10"]),
            "top1": sum(1 for r in sel if r[arm]["rank"] == 1),
            "mrr": round(sum(1.0 / r[arm]["rank"] for r in sel if r[arm]["rank"]) / n, 4),
        }

    def subset(lo, hi):
        return [r for r in rows if r["static_rank"] and lo <= r["static_rank"] <= hi]

    summary = {
        "chunks": census,
        "queries": len(rows),
        "all": {arm: score(rows, arm) for arm in arms},
        "static_rank_26_40": {arm: score(subset(26, 40), arm) for arm in arms},
        "static_rank_gt_40": {arm: score(subset(41, 10**9), arm) for arm in arms},
    }
    print(json.dumps(summary, indent=2))
    pathlib.Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
