#!/usr/bin/env python3
"""The shipped-configuration confirmation gate. Pre-registered in PREREG_SHIP_COND.md.

Runs the REAL binary with the ROUTER deciding everything (no depth/cap/quota
flags) so the arm under test is what a user gets. Compares against the banked
pre-fix records (A0), which are reused, never re-run.

Two corpora, one arm each pass:
  coreb  120 queries, doc-group metric (ranked chunk's file is a rel=2 doc)
  probe   48 scored queries, expected filename within the top 10

The `results` key is asserted present AND non-empty on every query -- a
wrong-key read returns [] silently and scored a false 0/17 once in this repo.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EGR, "bench/locator-rust"))
COREB_TREE = "/media/ray/data/scratch/coreb-locator-tree"
BINARY = "/media/ray/data/scratch/egr-ship-target/release/egr"


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((1 - p) * p / n + z * z / (4 * n * n)) ** 0.5
    return ((c - m) / d, (c + m) / d)


def run(query, target, extra, k):
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    t = time.time()
    p = subprocess.run([BINARY, "quick", query, target, "--json", "--k", str(k)]
                       + extra, capture_output=True, text=True, timeout=300, env=env)
    el = time.time() - t
    if p.returncode != 0:
        raise RuntimeError(f"quick failed: {p.stderr[-300:]}")
    d = json.loads(p.stdout)
    if "results" not in d:
        raise RuntimeError(f"no 'results' key (keys {sorted(d)[:6]})")
    return d["results"], el


def coreb_arm(extra, label):
    from coreb_gate import load_coreb
    qs, rel, docs, needed = load_coreb(120)
    recs = []
    for i, q in enumerate(qs):
        tg = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
        if not tg:
            continue
        res, el = run(q["query"], COREB_TREE, extra, 10)
        if not res:
            raise RuntimeError(f"empty results for {q['query_id']}")
        names = [os.path.basename(r["path"]).rsplit(".", 1)[0] for r in res]
        rank = next((j + 1 for j, n in enumerate(names) if n in tg), None)
        recs.append({"idx": i, "query_id": q["query_id"], "query": q["query"],
                     "rank": rank, "top1": bool(names and names[0] in tg),
                     "found10": bool(rank and rank <= 10),
                     "seconds": round(el, 2), "n_results": len(res)})
        print(f"  [{i:3d}] rank={rank} {el:.1f}s", file=sys.stderr)
    f = sum(1 for r in recs if r["found10"])
    t1 = sum(1 for r in recs if r["top1"])
    med = sorted(r["seconds"] for r in recs)[len(recs) // 2]
    print(f"{label}: found@10 {f}/{len(recs)} {wilson(f,len(recs))} "
          f"top1 {t1}/{len(recs)} {wilson(t1,len(recs))} median {med:.2f}s",
          file=sys.stderr)
    return {"label": label, "extra": extra, "records": recs,
            "found10": f, "top1": t1, "n": len(recs), "median_s": med,
            "found_ci": wilson(f, len(recs)), "top_ci": wilson(t1, len(recs))}


def probe_arm(extra, label):
    pools = json.load(open(os.path.join(EGR, "bench/window-locator-hs1/pools.json")))
    qs = pools["pools"]
    tree = os.path.join(EGR, "probe/corpus")
    ref = {r["idx"]: r for r in
           json.load(open(os.path.join(EGR, "bench/window-locator-hs1/arms.json")))["records"]}
    scored = sorted(i for i, r in ref.items() if r.get("rank_A") is not None)
    recs = []
    for i in scored:
        res, el = run(qs[i]["query"], tree, extra, 20)
        if not res:
            raise RuntimeError(f"empty results for probe idx {i}")
        names = [os.path.basename(r["path"]) for r in res]
        tg = set(qs[i]["targets"])
        rank = next((j + 1 for j, n in enumerate(names) if n in tg), None)
        recs.append({"idx": i, "query": qs[i]["query"], "rank": rank,
                     "top1": bool(names and names[0] in tg),
                     "found10": bool(rank and rank <= 10),
                     "seconds": round(el, 2), "banked_rank": ref[i]["rank_A"]})
    f = sum(1 for r in recs if r["found10"])
    t1 = sum(1 for r in recs if r["top1"])
    med = sorted(r["seconds"] for r in recs)[len(recs) // 2]
    print(f"{label}: found@10 {f}/{len(recs)} top1 {t1}/{len(recs)} median {med:.2f}s",
          file=sys.stderr)
    return {"label": label, "extra": extra, "records": recs,
            "found10": f, "top1": t1, "n": len(recs), "median_s": med,
            "found_ci": wilson(f, len(recs)), "top_ci": wilson(t1, len(recs))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["coreb", "probe", "both"], required=True)
    ap.add_argument("--extra", default="", help="extra flags, shell-style")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extra = a.extra.split() if a.extra else []
    out = {}
    t0 = time.time()
    if a.corpus in ("coreb", "both"):
        out["coreb"] = coreb_arm(extra, f"{a.label}-coreb")
    if a.corpus in ("probe", "both"):
        out["probe"] = probe_arm(extra, f"{a.label}-probe")
    out["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out} in {out['elapsed_s']}s", file=sys.stderr)


if __name__ == "__main__":
    main()
