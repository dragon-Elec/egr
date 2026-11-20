#!/usr/bin/env python3
"""The depth gate: does raising CoREB's static depth convert the named misses?

Pre-registered in PREREG_DEPTH.md (commit cbe08ff) before any inference.

THE TRAP THIS HARNESS GUARDS (pre-recorded in the prereg): the ladder harness
that produced the motivation read the JSON key `hits` and silently scored a false
0/17, because a wrong-key read returns `[]` with no error. Every query here
asserts `"results"` exists AND is non-empty before it is scored, and a violation
raises rather than scoring a silent zero.

Full pipeline: the judge RUNS (no --fast), because conversion by the judge is the
thing being measured.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
TREE = "/media/ray/data/scratch/coreb-locator-tree"
BINARY = os.path.join(EGR, "target/release/egr")

# The 17 known stage-1 pool misses, from the brief (verified rank=None in the
# banked wholefile_coreb.json records).
MISSES = [0, 10, 32, 43, 52, 59, 60, 74, 77, 81, 86, 88, 90, 94, 95, 104, 107]
# Never reachable at any depth tested; out of scope for this gate.
VOCAB_MISSES = [32, 77, 81, 94]

ARMS = {
    "A-replicate": [],
    "D40": ["--static-depth", "40", "--union-cap", "40"],
    "D50": ["--static-depth", "50", "--union-cap", "50"],
}


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


def mcnemar(gains, losses):
    """Exact two-sided McNemar p over discordant pairs."""
    from math import comb
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(p, 1.0)


def load_queries(limit=120):
    """The SAME 120-query set and order as coreb_gate.py."""
    sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))
    from coreb_gate import load_coreb
    qs, rel, docs, needed = load_coreb(limit)
    out = []
    for q in qs:
        tg = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
        if tg:
            out.append((q["query_id"], q["query"], sorted(tg)))
    return out


def run_one(query, targets, extra, k=10):
    """One real-binary run. Returns a record; raises on a silent-empty read."""
    cmd = [BINARY, "quick", query, TREE, "--json", "--k", str(k),
           "--per-file", "100"] + extra
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    elapsed = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"quick failed ({p.returncode}): {p.stderr[-400:]}")
    d = json.loads(p.stdout)
    # THE ASSERTION THE PREREG NAMES. A wrong key returns [] silently; refuse.
    if "results" not in d:
        raise RuntimeError(
            f"JSON has no 'results' key (keys: {sorted(d)[:8]}) -- this is the "
            "wrong-key trap that scored a false 0/17 in the ladder harness")
    results = d["results"]
    if not results:
        raise RuntimeError(f"empty 'results' for {query[:40]!r} -- refusing to score a zero")
    names = [os.path.basename(r["path"]).rsplit(".", 1)[0] for r in results]
    tset = set(targets)
    rank = next((i + 1 for i, n in enumerate(names) if n in tset), None)
    tm = d.get("timings_ms", {})
    return {
        "rank": rank,
        "top1": bool(names and names[0] in tset),
        "found10": bool(rank and rank <= 10),
        "n_results": len(results),
        "judge_pairs": tm.get("judge_pairs"),
        "seconds": round(elapsed, 2),
        "elapsed_ms": tm.get("total"),
        "names": names,
    }


def arm_table(records, arm):
    rs = records[arm]
    n = len(rs)
    found = sum(1 for r in rs if r["found10"])
    t1 = sum(1 for r in rs if r["top1"])
    lat = sorted(r["seconds"] for r in rs)
    pairs = [r["judge_pairs"] for r in rs if r["judge_pairs"] is not None]
    return {
        "n": n, "found10": found, "top1": t1,
        "found_ci": wilson(found, n), "top_ci": wilson(t1, n),
        "median_seconds": lat[n // 2],
        "pairs_per_q": (sum(pairs) / len(pairs)) if pairs else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="A-replicate,D40,D50")
    ap.add_argument("--limit", type=int, default=120)
    a = ap.parse_args()

    queries = load_queries(a.limit)
    print(f"{len(queries)} queries", file=sys.stderr)

    arms = [x for x in a.arms.split(",") if x]
    records = {k: [] for k in arms}
    started = time.time()

    for arm in arms:
        extra = ARMS[arm]
        print(f"\n=== {arm} ({' '.join(extra) or 'shipped defaults'})", file=sys.stderr)
        for qi, (qid, query, targets) in enumerate(queries):
            r = run_one(query, targets, extra)
            r.update({"idx": qi, "query_id": qid, "query": query,
                      "targets": targets, "arm": arm})
            records[arm].append(r)
            if qi % 20 == 0:
                print(f"  [{qi:3d}] rank={r['rank']} pairs={r['judge_pairs']} "
                      f"{r['seconds']:.1f}s", file=sys.stderr)
        json.dump({"arms": arms, "records": records,
                   "misses": MISSES, "vocab_misses": VOCAB_MISSES,
                   "elapsed_s": round(time.time() - started, 1)},
                  open(a.out, "w"), indent=1)
        t = arm_table(records, arm)
        print(f"  {arm}: found@10 {t['found10']}/{t['n']} "
              f"[{t['found_ci'][0]:.3f},{t['found_ci'][1]:.3f}] "
              f"top1 {t['top1']}/{t['n']} "
              f"median {t['median_seconds']:.2f}s pairs {t['pairs_per_q']}",
              file=sys.stderr)

    # ---- comparisons vs A-replicate -----------------------------------
    base = records[arms[0]]
    summary = {"arms": {k: arm_table(records, k) for k in arms},
               "vs_baseline": {}}
    for arm in arms[1:]:
        cur = records[arm]
        g = l = 0
        moved = []
        for b, c in zip(base, cur):
            if c["found10"] and not b["found10"]:
                g += 1
            elif b["found10"] and not c["found10"]:
                l += 1
            if b["rank"] != c["rank"]:
                moved.append({"idx": c["idx"], "query": c["query"][:60],
                              "before": b["rank"], "after": c["rank"],
                              "is_named_miss": c["idx"] in MISSES})
        summary["vs_baseline"][arm] = {
            "found_gains": g, "found_losses": l, "mcnemar_p": mcnemar(g, l),
            "top1_gains": sum(1 for b, c in zip(base, cur)
                              if c["top1"] and not b["top1"]),
            "top1_losses": sum(1 for b, c in zip(base, cur)
                               if b["top1"] and not c["top1"]),
            "moved": moved,
        }
        print(f"\n{arm} vs A-replicate: found +{g}/-{l} McNemar p={mcnemar(g,l):.4f}",
              file=sys.stderr)

    print(f"\ntotal {time.time()-started:.0f}s", file=sys.stderr)
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary["misses"] = MISSES
    summary["vocab_misses"] = VOCAB_MISSES
    json.dump(summary, open(a.out.replace(".json", "_summary.json"), "w"), indent=1)
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
