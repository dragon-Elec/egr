#!/usr/bin/env python3
"""CoREB doc-group scorer — bridges egr --json search output to orca-a's gate schema.

WHY THIS EXISTS: the depth-gate lane (orca-a) consumes per-query records
{query_id, query_text, targets, hits, found10, top1, rank, arm, pairs, seconds}
and its aggregates do Wilson + McNemar. This scorer drives the real binary
(`egr search --json`, the shipped chunker and search, replica numbers LABELLED
as replica numbers per AGENTS.md) over the CoREB t2c slice and emits that
record per query.

Doc-group logic: egr ranks CHUNKS; the gate scores DOCS. A doc is "found" if
any of its chunks lands in the ranked hits; doc rank = best chunk rank.
corpus_of_chunk is recovered from the chunk's source path, since egr embeds
one chunk per corpus doc file (docs are 59-5,346 chars, under the 2,000-char
cap only incidentally — long docs produce several chunks).

MEMORY DISCIPLINE: this is a driver, not an inference process — it shells out
to `egr` and holds only JSON records for 1,123 queries. Run egr itself under
sentinel when the corpus is indexed.

Usage:
  coreb_scorer.py --coreb COREB.json --corpus-dir dir/ --egr ../target/release/egr \
      --arm NAME --out records.jsonl [--k 10]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coreb", required=True, help="coreb_v2603.json (t2c slice)")
    ap.add_argument("--egr", required=True, help="path to the egr release binary")
    ap.add_argument("--arm", required=True, help="arm label written into every record")
    ap.add_argument("--out", required=True, help="output JSONL path")
    return ap.parse_args()


def run_query(egr, root, query: str, k: int) -> tuple[list[str], float]:
    """One egr search; returns (ordered chunk source paths, wall seconds)."""
    cmd = [
        egr, "search", "--json",
        # --k is chunk-level top-k (clamped 1..=100). Depth 30 so doc-group
        # top-10 is not starved by multi-chunk docs.
        "--k", "30",
        # per-file cap 0 = no suppression: doc-grouping happens here, not in egr;
        # egr's backfill would silently reorder our best-rank logic.
        "--per-file", "0",
        query,
    ]
    t0 = os.times()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=root, timeout=120)
    dt = sum(os.times()[:4]) - sum(t0[:4])
    if p.returncode != 0:
        # no silent failures: surface stderr verbatim (constraint 6)
        raise RuntimeError(f"egr search failed ({p.returncode}): {p.stderr.strip()[:400]}")
    out = json.loads(p.stdout)
    hits = []
    for h in out.get("hits", []):
        path = h.get("path") or h.get("file") or ""
        hits.append(os.path.basename(path))
    return hits, max(dt, 1e-3)


def doc_group(hits: list[str], k: int) -> list[str]:
    """Chunk paths -> ordered unique doc ids, keeping best-rank order."""
    seen, ordered = set(), []
    for h in hits:
        if h not in seen:
            seen.add(h)
            ordered.append(h)
            if len(ordered) >= k:
                break
    return ordered


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Analytic Wilson 95% interval — requested by the gate lane: analytic-first,
    bootstrap-as-curve; two churn false-positives were caught by Wilson+McNemar."""
    if n == 0:
        return (0.0, 1.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    a = parse_args()
    data = json.load(open(a.coreb))
    queries, qrels = data["queries"], data["qrels"]

    targets: dict[str, list[str]] = {}
    for r in qrels:
        targets.setdefault(r["query_id"], []).append(r["doc_id"])

    n_found = n_top1 = n_scored = 0
    with open(a.out, "w") as out:
        for q in queries:
            qid, qtext = q["query_id"], q["query"]
            gold = set(targets.get(qid, []))
            try:
                hits, secs = run_query(a.egr, os.path.dirname(a.coreb) or ".", qtext, 10)
            except RuntimeError as e:
                print(f"QUERY FAILED {qid}: {e}", file=sys.stderr)
                return 1  # one failed query is a recorded failure, not a skipped row
            docs = doc_group(hits, 10)
            rank = next((i + 1 for i, d in enumerate(docs) if d in gold), None)
            found10 = rank is not None
            top1 = rank == 1
            rec = {
                "query_id": qid,
                "query_text": qtext,
                "targets": sorted(gold),
                "hits": docs,
                "found10": found10,
                "top1": top1,
                "rank": rank,
                "arm": a.arm,
                "pairs": len(docs),
                "seconds": secs,
            }
            out.write(json.dumps(rec) + "\n")
            n_scored += 1
            n_found += found10
            n_top1 += top1

    p_f, p_1 = n_found / n_scored, n_top1 / n_scored
    wf = wilson(p_f, n_scored)
    w1 = wilson(p_1, n_scored)
    print(
        f"{a.arm}: found@10 {n_found}/{n_scored} = {p_f:.3f} "
        f"Wilson [{wf[0]:.3f}, {wf[1]:.3f}]  "
        f"top1 {n_top1}/{n_scored} = {p_1:.3f} Wilson [{w1[0]:.3f}, {w1[1]:.3f}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
