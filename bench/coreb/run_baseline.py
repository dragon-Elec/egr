#!/usr/bin/env python3
"""CoREB T2C baseline: drive the real `egr quick --json` over the code corpus.

Evaluates release_v2603 text2code (T2C) retrieval:
  1,123 queries x 1,744 code docs (each doc is one egr chunk, 1-5 KB).
Corpus is materialized to one file per doc (named by code_id) in a workdir;
the driver is committed, the temp corpus is disposable.

Scoring (per the CoREB graded scheme):
  - graded nDCG@10: rel=2 counts full (gain 2), rel=1 counts 0.5
    (rel=1 is a same-problem HARD NEGATIVE, not a positive).
  - recall@10 on rel=2 only: (# rel=2 docs in top-10) / (# rel=2 docs total).
  - mean latency from egr's timings_ms.total.
  - a breakdown by sub_query_type (abbreviated / full_description /
    algorithm_search / description_search) to localize where the stack fails.

Discipline (AGENTS.md / probe harness rules):
  - every run: explicit timeout (120s), stderr kept in results/errors.log,
    per-run rc checked; one failure is recorded, not fatal.
  - dry-run one query and inspect the record before the loop.
  - --limit N runs a deterministic first-N subset (default: full set).
  - --stride N keeps every Nth query (default 1 = all); for a memory-tight box,
    --limit 4 gives the full set at stride 4 (~280 queries) and the run is
    labelled a stride-4 subset in BASELINE.md.

Usage:
  python3 bench/coreb/run_baseline.py [--release v2603] [--limit N] [--stride N]
                                      [--k 10] [--corpus-dir /tmp/opencode/coreb-corpus]
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EGR = os.path.join(REPO, "target/release/egr")
DATA = os.path.join(REPO, "bench/coreb")
OUTDIR = os.path.join(REPO, "bench/coreb/results")
LOG = os.path.join(OUTDIR, "errors.log")
WORKDIR = "/tmp/opencode/coreb-corpus"


def qfile(release, name):
    return os.path.join(DATA, f"release_{release}", f"{name}-release_{release}-00000-of-00001.parquet")


def materialize_corpus(df, workdir):
    """One file per doc, named <code_id><ext>. Called once; idempotent."""
    ext_by_lang = {
        "python": ".py", "cpp": ".cpp", "java": ".java", "go": ".go",
        "ruby": ".rb", "c": ".c", "rust": ".rs", "javascript": ".js",
    }
    if os.path.isdir(workdir) and len(os.listdir(workdir)) == len(df):
        return workdir  # already materialized
    if os.path.isdir(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir, exist_ok=True)
    for _, row in df.iterrows():
        ext = ext_by_lang.get(str(row["language"]), ".txt")
        with open(os.path.join(workdir, f"{row['code_id']}{ext}"), "w", encoding="utf-8") as f:
            f.write(str(row["code"]))
    return workdir


def code_id_from_path(path):
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem


def dcg(gains):
    """Discounted cumulative gain, log2 discount."""
    return sum(g / (1.0 if i == 0 else math.log2(i + 1)) for i, g in enumerate(gains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="v2603")
    ap.add_argument("--limit", type=int, default=0, help="first-N deterministic subset (0 = full set)")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth query (1 = all)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--corpus-dir", default=WORKDIR)
    ap.add_argument("--egr", default=EGR)
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    with open(LOG, "w") as f:
        f.write("")

    queries = pd.read_parquet(qfile(args.release, "text2code_queries"))
    qrels = pd.read_parquet(qfile(args.release, "text2code_qrels"))
    corpus = pd.read_parquet(qfile(args.release, "code_corpus"))
    print(f"loaded: {len(queries)} queries, {len(qrels)} qrels, {len(corpus)} corpus docs", flush=True)
    print("first parsed query:", repr(str(queries.iloc[0]['query'])[:80]), flush=True)
    assert str(queries.iloc[0]["query"]).strip() and queries.iloc[0]["query"] != "semantic", \
        "query column is wrong - aborting"

    corpus_dir = materialize_corpus(corpus, args.corpus_dir)
    print(f"corpus materialized at {corpus_dir}", flush=True)
    nfiles = len(os.listdir(corpus_dir))
    total_bytes = sum(os.path.getsize(os.path.join(corpus_dir, f)) for f in os.listdir(corpus_dir))
    print(f"corpus: {nfiles} files, {total_bytes/1e6:.2f} MB", flush=True)

    # qrels grouped: query_id -> {doc_id: rel}
    rel_by_q = {}
    for _, r in qrels.iterrows():
        rel_by_q.setdefault(r["query_id"], {})[r["doc_id"]] = int(r["relevance"])

    # sub_query_type per query, for the failure-localization breakdown.
    subtype_by_q = dict(zip(queries["query_id"], queries["sub_query_type"]))

    qids = list(queries["query_id"])
    if args.limit:
        qids = qids[: args.limit]
    if args.stride > 1:
        qids = qids[:: args.stride]

    outpath = os.path.join(OUTDIR, f"baseline_{args.release}_t2c.jsonl")
    with open(outpath, "w") as fout:
        for i, qid in enumerate(qids):
            qtext = str(queries.loc[queries["query_id"] == qid, "query"].iloc[0])
            rec = {"query_id": qid, "query": qtext,
                   "sub_query_type": subtype_by_q.get(qid)}
            t0 = time.time()
            try:
                p = subprocess.run(
                    [args.egr, "quick", qtext, corpus_dir, "--json", "--k", str(args.k)],
                    capture_output=True, text=True, timeout=120,
                )
                rc = p.returncode
            except subprocess.TimeoutExpired:
                rc = -9
                p = None
            wall = time.time() - t0
            if rc != 0 or p is None:
                msg = "TIMEOUT(120s)" if p is None else (p.stderr or "")[-300:]
                with open(LOG, "a") as lf:
                    lf.write(f"FAIL rc={rc} qid={qid} q={qtext!r}\n{msg}\n")
                rec.update({"rc": rc, "ranked": [], "error": msg})
                fout.write(json.dumps(rec) + "\n")
                if i % 50 == 0:
                    print(f"[{i+1}/{len(qids)}] FAIL rc={rc} {qid}", flush=True)
                continue
            try:
                d = json.loads(p.stdout)
            except Exception as e:  # noqa: BLE001
                with open(LOG, "a") as lf:
                    lf.write(f"PARSE FAIL qid={qid}: {e}\nstdout[:500]={p.stdout[:500]!r}\n")
                rec.update({"rc": rc, "ranked": [], "error": f"parse: {e}"})
                fout.write(json.dumps(rec) + "\n")
                continue
            ranked = [code_id_from_path(r["path"]) for r in d.get("results", [])]
            t = d.get("timings_ms", {})
            rec.update({
                "rc": 0,
                "ranked": ranked,
                "total_ms": t.get("total", 0),
                "rerank_ms": t.get("rerank", 0),
                "wall_s": round(wall, 2),
                "est_s": d.get("est_seconds"),
                "mode": d.get("mode"),
            })
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if i % 50 == 0:
                print(f"[{i+1}/{len(qids)}] {qid} top={ranked[:3]} {rec.get('total_ms')}ms", flush=True)

    # ---- score ----
    rows = [json.loads(l) for l in open(outpath) if l.strip()]
    n = len(rows)
    ndcgs, recalls, lats = [], [], []
    n_fail = 0
    # per-sub_query_type accumulators: [n, ndcg_sum, recall_sum]
    by_type = {}
    for r in rows:
        rels = rel_by_q.get(r["query_id"], {})
        gains_all = sorted(rels.values(), reverse=True)
        if not gains_all:
            continue
        # graded gains: rel2 -> 2.0, rel1 -> 0.5
        gmap = {2: 2.0, 1: 0.5}
        got = [gmap.get(rels.get(d), 0.0) for d in r["ranked"][: args.k]]
        ideal = [gmap[g] for g in gains_all[: args.k]]
        d_ = dcg(got)
        i_ = dcg(ideal)
        nd = d_ / i_ if i_ > 0 else 0.0
        ndcgs.append(nd)
        rel2 = {d for d, g in rels.items() if g == 2}
        rc = 0.0
        if rel2:
            # UNIQUE-doc recall: `egr quick` can return the same doc id more
            # than once in one top-k (multiple chunks of the same file), and
            # counting occurrences let one query score 2.0 on a 1-rel pool.
            # Count the distinct retrieved rel2 docs, capped by pool size.
            hit = len({d for d in r["ranked"][: args.k] if d in rel2})
            rc = min(hit, len(rel2)) / len(rel2)
            recalls.append(rc)
        t = r.get("sub_query_type") or "unknown"
        acc = by_type.setdefault(t, [0, 0.0, 0.0, 0])
        acc[0] += 1
        acc[1] += nd
        acc[2] += rc
        acc[3] += 1 if rel2 else 0
        if r.get("rc", 0) != 0:
            n_fail += 1
        if r.get("total_ms"):
            lats.append(r["total_ms"])

    def mean(x):
        return sum(x) / len(x) if x else 0.0

    subset = "full" if not args.limit else f"first {args.limit}"
    if args.stride > 1:
        subset += f" at stride {args.stride}"

    summary = {
        "release": args.release,
        "subset": subset,
        "n_queries": n,
        "n_scored": len(ndcgs),
        "n_failed": n_fail,
        "graded_ndcg@10": round(mean(ndcgs), 4),
        "recall@10_rel2": round(mean(recalls), 4),
        "mean_total_ms": round(mean(lats), 1),
        "mean_total_s": round(mean(lats) / 1000.0, 2),
    }
    # per-type table (only types that actually occurred in this subset)
    type_rows = []
    for t in sorted(by_type):
        n_t, nd_sum, rc_sum, n_rel2 = by_type[t]
        type_rows.append((t, n_t, nd_sum / n_t if n_t else 0.0,
                          rc_sum / n_rel2 if n_rel2 else 0.0, n_rel2))
    summary["per_sub_query_type"] = [
        {"sub_query_type": t, "n": n_t,
         "graded_ndcg@10": round(nd, 4),
         "recall@10_rel2": round(rc, 4), "n_rel2": nr}
        for t, n_t, nd, rc, nr in type_rows
    ]
    print(json.dumps(summary, indent=2), flush=True)

    md = os.path.join(OUTDIR, "BASELINE.md")
    with open(md, "w") as f:
        f.write(f"# CoREB T2C baseline ({args.release})\n\n")
        f.write("Current stack: `egr quick --json --k 10` over the materialized code corpus\n")
        f.write("(one file per doc, named by code_id). Graded scheme: rel=2 gain 2.0, rel=1 gain 0.5.\n\n")
        f.write("| metric | value |\n|---|---|\n")
        for k, v in summary.items():
            if k == "per_sub_query_type":
                continue
            f.write(f"| {k} | {v} |\n")
        f.write("\n## By sub_query_type\n\n")
        f.write("recall@10_rel2 is conditioned on rel=2 relevant docs existing for the\n")
        f.write("query (n_rel2 = how many scored queries in that type had any).\n\n")
        f.write("| sub_query_type | n | graded ndcg@10 | rel2 recall@10 | n_rel2 |\n")
        f.write("|---|---|---|---|---|\n")
        for t, n_t, nd, rc, nr in type_rows:
            f.write(f"| {t} | {n_t} | {nd:.4f} | {rc:.4f} | {nr} |\n")
        f.write(f"\nCorpus: {nfiles} files, {total_bytes/1e6:.2f} MB.\n")
        f.write(f"Per-query ranks: `{os.path.relpath(outpath, REPO)}`.\n")
        f.write(f"Errors (if any): `{os.path.relpath(LOG, REPO)}`.\n")
    print(f"wrote {outpath} and {md}", flush=True)


if __name__ == "__main__":
    main()
