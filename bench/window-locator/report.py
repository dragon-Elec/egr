#!/usr/bin/env python3
"""Gate Arm A against the committed f2llm baseline, then compare the arms.

Emits:
  results/gate_check.json   Arm A vs committed ranks_f2llm_probe.json
  results/report.md         the human table set
  results/metrics.json      machine numbers

The gate is the point of the whole lane: a replica that cannot reproduce the
known f2llm rerank path cannot be trusted to measure a change to that path.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

from metrics import head_to_head, summarize, wilson  # noqa: E402

GATE = f"{EGR}/bench/ettin-reranker/results/eval-gate"
HS = f"{EGR}/bench/hs-rerank-1/results"


def gate_check(records):
    committed = json.load(open(f"{GATE}/ranks_f2llm_probe.json"))
    if len(committed) != len(records):
        raise ValueError(f"committed {len(committed)} vs records {len(records)}")
    mism = []
    for c, r in zip(committed, records):
        if c["query"] != r["query"]:
            raise ValueError(f"query order drifted: {c['query']!r} vs {r['query']!r}")
        if c["best_rank"] != r["best_rank_a"]:
            mism.append(
                {"idx": r["idx"], "query": r["query"],
                 "committed": c["best_rank"], "arm_a": r["best_rank_a"]}
            )
    return {
        "n": len(records),
        "n_exact": len(records) - len(mism),
        "n_mismatch": len(mism),
        "mismatches": mism,
        "committed_src": "bench/ettin-reranker/results/eval-gate/ranks_f2llm_probe.json",
    }


def by_stratum(records, key):
    out = {}
    for r in records:
        out.setdefault(r["stratum"], []).append({"best_rank": r[key]})
    return {k: summarize(v) for k, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=f"{HERE}/results/arms_committed.json")
    ap.add_argument("--out-dir", default=f"{HERE}/results")
    a = ap.parse_args()

    doc = json.load(open(a.arms))
    recs = doc["records"]
    tim = doc["timings_s"]

    gate = gate_check(recs)
    print(
        f"GATE: Arm A reproduces committed f2llm probe ranks "
        f"{gate['n_exact']}/{gate['n']} (mismatches {gate['n_mismatch']})"
    )
    for m in gate["mismatches"]:
        print(f"  MISMATCH idx{m['idx']} committed={m['committed']} arm_a={m['arm_a']} {m['query'][:50]!r}")

    rows = []
    for r in recs:
        rows.append({
            "A": r["best_rank_a"], "B": r["best_rank_b"], "C": r["best_rank_c"],
            "movable": 1 if r["n_long_candidates"] > 0 else 0,
            "windows_moved": r["windows_moved"],
        })

    metrics = {
        "pools": doc["pools"],
        "gate": gate,
        "arms": {
            "A": summarize([{"best_rank": r["A"]} for r in rows]),
            "B": summarize([{"best_rank": r["B"]} for r in rows]),
            "C": summarize([{"best_rank": r["C"]} for r in rows]),
        },
        "by_stratum": {
            "A": by_stratum(recs, "best_rank_a"),
            "B": by_stratum(recs, "best_rank_b"),
            "C": by_stratum(recs, "best_rank_c"),
        },
        "h2h": {
            "B_vs_A": head_to_head(rows, "A", "B"),
            "C_vs_A": head_to_head(rows, "A", "C"),
            "C_vs_B": head_to_head(rows, "B", "C"),
        },
        "movable": {
            "queries_with_any_long_candidate": sum(r["movable"] for r in rows),
            "queries_where_locator_picked_nonzero_window": sum(
                1 for r in rows if r["windows_moved"] > 0
            ),
            "total_windows_moved": sum(r["windows_moved"] for r in rows),
            "queries_with_no_long_candidate": sum(1 for r in rows if not r["movable"]),
            # THE decision-relevant number: the relevant chunk itself is longer
            # than the slice, so today's judge is guaranteed to be reading a
            # truncated version of the answer.
            "queries_whose_relevant_chunk_exceeds_slice": sum(
                1 for r in recs if r.get("rel_has_long_chunk")
            ),
            "relevant_chunk_word_counts": {
                "all": sorted(
                    n for r in recs for n in r.get("rel_word_counts", [])
                ),
            },
        },
        "timings_s": tim,
        "n_queries": len(rows),
    }

    # Wilson on rec@10 for A and B (the denominator is scored queries)
    for arm in ("A", "B", "C"):
        m = metrics["arms"][arm]
        k = m["hits"]["rec10"]
        lo, hi = wilson(k, m["n"])
        m["rec10_wilson95"] = [lo, hi]

    os.makedirs(a.out_dir, exist_ok=True)
    with open(f"{a.out_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    with open(f"{a.out_dir}/gate_check.json", "w") as f:
        json.dump(gate, f, indent=1)

    print("\n| arm | scored | top1 | top3 | rec@10 | MRR |")
    print("|---|---|---|---|---|---|")
    for arm in ("A", "B", "C"):
        m = metrics["arms"][arm]
        print(f"| {arm} | {m['n']}/{m['n_total']} | {m['top1']:.3f} | "
              f"{m['top3']:.3f} | {m['rec10']:.3f} | {m['mrr']:.4f} |")
    print("\nhead-to-head:", json.dumps(metrics["h2h"], indent=1))
    print("\nmovable:", json.dumps(metrics["movable"], indent=1))
    print("\ntimings_s:", tim)


if __name__ == "__main__":
    main()
