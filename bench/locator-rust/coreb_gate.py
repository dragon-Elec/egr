#!/usr/bin/env python3
"""CoREB doc-level gate for `--locator`. Pre-registered in PREREG_COREB.md.

Runs the REAL binary (`egr quick --json`) once per query per arm and grades at
the DOCUMENT level: a hit at rank k counts when the chunk at rank k belongs to a
rel=2 document. That substitution is declared in the prereg — CoREB's qrels
carry no passage offsets.

One model session per run (each `egr quick` is its own process, so this is
naturally serialized). Nothing is run concurrently.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EGR = os.path.dirname(os.path.dirname(HERE))
RELEASE = os.path.join(EGR, "bench/coreb/release_v2603")
EXT = {"python": "py", "cpp": "cpp", "go": "go", "java": "java", "ruby": "rb"}


def load_coreb(limit, n_docs_floor=300):
    import pyarrow.parquet as pq

    corpus = pq.read_table(os.path.join(RELEASE, "code_corpus-release_v2603-00000-of-00001.parquet"))
    docs = {r["code_id"]: r for r in corpus.to_pylist()}
    queries = pq.read_table(
        os.path.join(RELEASE, "text2code_queries-release_v2603-00000-of-00001.parquet")
    ).to_pylist()
    qrels = pq.read_table(
        os.path.join(RELEASE, "text2code_qrels-release_v2603-00000-of-00001.parquet")
    ).to_pylist()

    rel = {}
    for row in qrels:
        rel.setdefault(row["query_id"], {})[row["doc_id"]] = row["relevance"]

    picked = [q for q in queries if q["language_constraint"] == "none"]
    # Keep only queries whose qrels touch docs we actually have.
    picked = [q for q in picked if any(d in docs for d in rel.get(q["query_id"], {}))]
    picked = picked[:limit]

    needed = set()
    for q in picked:
        for d in rel.get(q["query_id"], {}):
            if d in docs:
                needed.add(d)
    print(f"coreb: {len(picked)} queries, {len(needed)} docs to write", file=sys.stderr)
    if len(needed) < n_docs_floor:
        print(
            f"WARNING: only {len(needed)} docs — the gate is narrower than the "
            f"{n_docs_floor} the prereg treats as meaningful",
            file=sys.stderr,
        )

    # Top-up from untouched docs so the tree is not trivially small: a corpus of
    # exactly the answer docs would make every arm score ~1.0 and measure nothing.
    others = [cid for cid in docs if cid not in needed]
    needed |= set(others[: max(0, n_docs_floor * 3 - len(needed))])
    return picked, rel, docs, needed


def write_tree(docs, needed, root):
    if os.path.isdir(root):
        shutil.rmtree(root)
    for cid in sorted(needed):
        d = docs[cid]
        lang = d.get("language") or "txt"
        sub = os.path.join(root, lang)
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, f"{cid}.{EXT.get(lang, 'txt')}"), "w") as f:
            f.write(d["code"])


def run_arm(binary, tree, queries, rel, docs, mode, k, log_path):
    hits = {"top1": 0, "top10": 0, "n": 0}
    started = time.time()
    per_query = []
    with open(log_path, "w") as log:
        for i, q in enumerate(queries):
            target_docs = {d for d, r in rel.get(q["query_id"], {}).items() if r == 2}
            if not target_docs:
                continue
            cmd = [
                binary, "quick", q["query"], tree,
                "--json", "--k", str(k), "--locator", mode, "--detail", "paths",
            ]
            env = dict(os.environ)
            env.pop("ORT_DYLIB_PATH", None)
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
            except subprocess.TimeoutExpired:
                log.write(f"[{i}] TIMEOUT\n")
                continue
            log.write(f"[{i}] exit={p.returncode} query={q['query'][:60]!r}\n")
            if p.stderr:
                log.write(p.stderr[-2000:] + "\n")
            if p.returncode != 0:
                continue
            try:
                out = json.loads(p.stdout)
            except json.JSONDecodeError:
                continue
            if "results" not in out:
                continue
            # doc id recovered from the filename the tree writer chose
            def doc_of(path):
                base = os.path.basename(path)
                return base.rsplit(".", 1)[0]

            got = [doc_of(r["path"]) for r in out["results"]]
            hits["n"] += 1
            if got and got[0] in target_docs:
                hits["top1"] += 1
            if any(g in target_docs for g in got[:10]):
                hits["top10"] += 1
            per_query.append({
                "query_id": q["query_id"],
                "rank": next((j + 1 for j, g in enumerate(got) if g in target_docs), None),
                "top1": bool(got and got[0] in target_docs),
                "pairs": out.get("timings_ms", {}).get("judge_pairs"),
                "locator": out.get("locator"),
            })
    return hits, per_query, time.time() - started


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - m) / d, (c + m) / d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--tree", default="/media/ray/data/scratch/coreb-locator-tree")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="off,pick,maxsim-rrf")
    args = ap.parse_args()

    queries, rel, docs, needed = load_coreb(args.limit)
    write_tree(docs, needed, args.tree)

    result = {"limit": args.limit, "k": args.k, "n_docs": len(needed), "arms": {}}
    for mode in [m for m in args.modes.split(",") if m]:
        log = os.path.join("/media/ray/data/scratch", f"coreb-{mode}.log")
        h, per, secs = run_arm(args.binary, args.tree, queries, rel, docs, mode, args.k, log)
        lo, hi = wilson(h["top10"], h["n"])
        lo1, hi1 = wilson(h["top1"], h["n"])
        result["arms"][mode] = {
            "found10": h["top10"], "top1": h["top1"], "n": h["n"],
            "found10_ci": [lo, hi], "top1_ci": [lo1, hi1],
            "seconds": round(secs, 1), "per_query": per,
        }
        print(
            f"{mode:12s} found@10 {h['top10']:3d}/{h['n']} "
            f"[{lo:.3f},{hi:.3f}]  top1 {h['top1']:3d}/{h['n']} "
            f"[{lo1:.3f},{hi1:.3f}]  {secs:.0f}s",
            file=sys.stderr,
        )
        json.dump(result, open(args.out, "w"), indent=1)

    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
