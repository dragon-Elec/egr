#!/usr/bin/env python
"""Delta table: committed gate (2048 truncation) vs native context (8192).

Reads the committed gate summaries and the native-ctx outputs and prints the
per-subtype deltas plus the pre-registered verdict arithmetic:

  criterion (pre-registered by the Orchestrator): if bekko's CoREB rel2 rec@10
  at 8192 lands within 5 points of f2llm's 0.6614, the original FAIL is
  re-examined; if the gap stays > 5 points, the loss is real and the verdict
  stands.

Also quantifies the latency cost of native context from the recorded
embed_seconds fields.

Usage: compare.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GATE = os.path.dirname(HERE)


def load(p, required=True):
    if not os.path.exists(p):
        raise SystemExit(f"missing required input: {p}")
    return json.load(open(p))["summary"]


def row(label, s, keys=("graded_ndcg@10", "recall@10_rel2")):
    return (f"| {label} | {s['n_scored']} | " +
            " | ".join(f"{s[k]:.4f}" for k in keys) + " |")


def main():
    old = load(f"{GATE}/coreb_bekko_t2c.json")
    new = load(f"{HERE}/coreb_bekko_t2c_native.json")
    f2 = load(f"{GATE}/coreb_f2llm_t2c.json")

    print("# CoREB v2603 T2C — 2048-truncated gate vs native (8192) bekko\n")
    print("| model / setting | n | graded nDCG@10 | rel2 rec@10 |")
    print("|---|---|---|---|")
    print(row("bekko @2048 (committed gate)", old))
    print(row("bekko @8192 (native)", new))
    print(row("f2llm @2048 (committed, reused)", f2))

    d_ndcg = new["graded_ndcg@10"] - old["graded_ndcg@10"]
    d_rec = new["recall@10_rel2"] - old["recall@10_rel2"]
    print(f"\n**bekko delta (8192 - 2048):** nDCG@10 {d_ndcg:+.4f}  "
          f"rel2 rec@10 {d_rec:+.4f}\n")

    print("## Per-sub_query_type\n")
    print("| sub_query_type | n | nDCG@10 @2048 | nDCG@10 @8192 | Δ | rel2 rec@10 @2048 | rel2 rec@10 @8192 | Δ |")
    print("|---|---|---|---|---|---|---|---|")
    ot = {t["sub_query_type"]: t for t in old["per_sub_query_type"]}
    nt = {t["sub_query_type"]: t for t in new["per_sub_query_type"]}
    for t in sorted(ot):
        o, n = ot[t], nt[t]
        print(f"| {t} | {o['n']} | {o['graded_ndcg@10']:.4f} | {n['graded_ndcg@10']:.4f} | "
              f"{n['graded_ndcg@10']-o['graded_ndcg@10']:+.4f} | "
              f"{o['recall@10_rel2']:.4f} | {n['recall@10_rel2']:.4f} | "
              f"{n['recall@10_rel2']-o['recall@10_rel2']:+.4f} |")

    gap = f2["recall@10_rel2"] - new["recall@10_rel2"]
    gap_old = f2["recall@10_rel2"] - old["recall@10_rel2"]
    print(f"\n## Verdict arithmetic (rel2 rec@10 vs f2llm {f2['recall@10_rel2']:.4f})\n")
    print(f"  gap at 2048 : {gap_old:+.4f} ({(gap_old/f2['recall@10_rel2'])*100:.1f}% rel of f2llm)")
    print(f"  gap at 8192 : {gap:+.4f} ({(gap/f2['recall@10_rel2'])*100:.1f}% rel of f2llm)")
    print(f"  narrowing from native context: {(gap_old-gap)*100:+.2f} pts")
    verdict = ("RE-EXAMINE (within 5 pts)" if abs(gap) <= 0.05
               else "FAIL STANDS (gap > 5 pts)")
    print(f"  criterion |gap| <= 0.05 -> **{verdict}**")

    ndcg_gap = f2["graded_ndcg@10"] - new["graded_ndcg@10"]
    print(f"  (secondary) nDCG@10 gap at 8192: {ndcg_gap:+.4f}")

    print("\n## Latency cost of native context\n")
    print(f"  bekko doc embed @8192 : {new.get('embed_seconds')}s  (gate @2048: ~413s from run_coreb.log)")
    print(f"  f2llm doc embed @2048 : {f2.get('embed_seconds', 'n/a (committed row)')}s")
    print(f"  docs >2048 tok: {new.get('docs_over_2048')}/1744")
    print(f"  rel2 docs >2048 tok: {new.get('rel2_docs_over_2048')}/{new.get('rel2_docs_total')}")

    out = {"gate_2048": old, "native_8192": new, "f2llm_2048": f2,
           "delta": {"ndcg@10": d_ndcg, "recall@10_rel2": d_rec},
           "gap_vs_f2llm": {"at_2048": gap_old, "at_8192": gap, "verdict": verdict}}
    json.dump(out, open(f"{HERE}/compare_native.json", "w"), indent=1)
    print(f"\nwrote {HERE}/compare_native.json")


if __name__ == "__main__":
    main()
