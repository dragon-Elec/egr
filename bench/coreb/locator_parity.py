#!/usr/bin/env python3
"""CoREB `--locator` gate: the three arms through the port AND the binary.

Sibling of `quick_parity.py` and deliberately built on its staging, selection and
comparison helpers (imported, not copied): one file per document under
``<tree>/<language>/<code_id>.<ext>``, the first 120 ``language_constraint ==
"none"`` queries in parquet order, 900 staged files.

The question: does the Python locator (`pyegr/locator.py`, ported from
`crates/egr-core/src/quick/locator.rs`) reproduce the oracle's three arms on the
corpus where they were measured to HURT?

  * `off`        head slice, judge order (the shipped default)
  * `pick`       the located window REPLACES the head slice (1.00x pairs)
  * `maxsim-rrf` the head slice decides, then RRF(k=60) fuses the judge order
                 with a SECOND judge draw over the located window
                 (`1 + windowed/candidates` pairs)

Every run pins ``--infer-runtime ort``. The banked table
(`bench/locator-rust/coreb_gate.json`) was produced before the GPU judge became
the default, so its numbers are ORT numbers; pinning both front ends keeps the
comparison about the locator rather than about a +2 top-1 judge swap.

Grading is the banked one: doc-group, a rank-k chunk counts when it belongs to a
rel=2 document (CoREB qrels carry no passage offsets).

Discipline (AGENTS.md probe-harness rules): explicit timeout per run, stderr
kept, rc checked, one failure recorded rather than fatal, serial (one daemon, one
judge), and the first query is inspected before the loop runs on.

Usage:
  python3 bench/coreb/locator_parity.py \\
      --tree /tmp/opencode/coreb/tree --socket /tmp/opencode/loc/d.sock \\
      --out bench/coreb/results/locator_parity_v2603.json
"""
import argparse
import json
import os
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BANKED = os.path.join(REPO, "bench/locator-rust/coreb_gate.json")
OUTDIR = os.path.join(HERE, "results")
ARMS = ("off", "pick", "maxsim-rrf")

sys.path.insert(0, HERE)

import quick_parity as qp  # noqa: E402  (same directory; import after sys.path)


def run_arm(
    *,
    arm: str,
    binary: str,
    tree: str,
    queries: list[dict[str, Any]],
    rel: dict[str, dict[str, int]],
    env: dict[str, str],
    k: int,
    runtime: str,
    timeout: int,
    log,
) -> dict[str, Any]:
    """One arm through both front ends, per query, serial."""
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(queries):
        qid = q["query_id"]
        text = str(q["query"])
        target_docs = {d for d, r in rel.get(qid, {}).items() if r == 2}
        if not target_docs:
            continue
        bcmd = [
            binary, "quick", text, tree, "--json", "--k", str(k),
            "--detail", "paths", "--locator", arm,
        ]
        pcmd = [
            sys.executable, "-m", "pyegr", "quick", text, tree, "--json",
            "--k", str(k), "--detail", "paths", "--locator", arm,
        ]
        if runtime != "auto":
            bcmd += ["--infer-runtime", runtime]
            pcmd += ["--infer-runtime", runtime]
        b = qp.run_one(bcmd, env, timeout)
        p = qp.run_one(pcmd, env, timeout)
        rec: dict[str, Any] = {
            "i": i,
            "query_id": qid,
            "rc_binary": b["rc"],
            "rc_port": p["rc"],
            "wall_binary_s": b["wall_s"],
            "wall_port_s": p["wall_s"],
        }
        if b["rc"] != 0 or p["rc"] != 0:
            rec["error"] = {"binary": b.get("error"), "port": p.get("error")}
            rec["diffs"] = []
            rows.append(rec)
            log.write(
                f"FAIL arm={arm} i={i} qid={qid} rc={b['rc']}/{p['rc']}\n"
                f"  binary: {(b.get('error') or b.get('stdout') or '')[:400]}\n"
                f"  port:   {(p.get('error') or p.get('stdout') or '')[:400]}\n"
            )
            continue
        db, dp = b["doc"], p["doc"]
        bs = qp.score(db, target_docs, k)
        ps = qp.score(dp, target_docs, k)
        rec["binary"] = bs
        rec["port"] = ps
        rec["pairs"] = [
            (db.get("timings_ms") or {}).get("judge_pairs"),
            (dp.get("timings_ms") or {}).get("judge_pairs"),
        ]
        rec["locator_ms"] = [
            (db.get("timings_ms") or {}).get("locator"),
            (dp.get("timings_ms") or {}).get("locator"),
        ]
        rec["locator_field"] = [db.get("locator"), dp.get("locator")]
        rec["mode"] = [db.get("mode"), dp.get("mode")]
        rec["judge"] = [db.get("judge"), dp.get("judge")]
        d = qp.diff(db, dp)
        rec["diffs"] = d
        rec["identical"] = not d
        rows.append(rec)
        log.write(
            f"arm={arm} i={i} qid={qid} rank={bs['rank']}/{ps['rank']} "
            f"pairs={rec['pairs'][0]}/{rec['pairs'][1]} "
            f"loc={rec['locator_ms'][0]}/{rec['locator_ms'][1]} "
            f"diffs={len(d)}\n"
        )
        if i == 0:
            print(
                f"dry-run arm={arm}: {json.dumps(rec, default=str)[:900]}",
                flush=True,
            )
    return {"rows": rows}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if "binary" in r]
    n = len(ok)
    bf = sum(1 for r in ok if r["binary"]["found10"])
    pf = sum(1 for r in ok if r["port"]["found10"])
    bt = sum(1 for r in ok if r["binary"]["top1"])
    pt = sum(1 for r in ok if r["port"]["top1"])
    pairs_b = [r["pairs"][0] for r in ok if r["pairs"][0] is not None]
    pairs_p = [r["pairs"][1] for r in ok if r["pairs"][1] is not None]
    return {
        "n": n,
        "failed": len(rows) - n,
        "binary": {"found10": bf, "top1": bt},
        "port": {"found10": pf, "top1": pt},
        "identical": sum(1 for r in ok if r["identical"]),
        "differing": sum(1 for r in ok if not r["identical"]),
        "pairs_binary": {
            "total": sum(pairs_b),
            "mean": round(sum(pairs_b) / max(1, len(pairs_b)), 2),
        },
        "pairs_port": {
            "total": sum(pairs_p),
            "mean": round(sum(pairs_p) / max(1, len(pairs_p)), 2),
        },
        "found10_only_binary": sum(
            1 for r in ok if r["binary"]["found10"] and not r["port"]["found10"]
        ),
        "found10_only_port": sum(
            1 for r in ok if r["port"]["found10"] and not r["binary"]["found10"]
        ),
        "top1_only_binary": sum(
            1 for r in ok if r["binary"]["top1"] and not r["port"]["top1"]
        ),
        "top1_only_port": sum(
            1 for r in ok if r["port"]["top1"] and not r["binary"]["top1"]
        ),
        "mean_wall_binary_s": round(
            sum(r["wall_binary_s"] for r in ok) / max(1, n), 2
        ),
        "mean_wall_port_s": round(sum(r["wall_port_s"] for r in ok) / max(1, n), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/media/ray/data/scratch/egr-target/release/egr")
    ap.add_argument("--tree", default="/tmp/opencode/coreb/tree")
    ap.add_argument("--socket", default="/tmp/opencode/loc/d.sock")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--runtime", default="ort", help="--infer-runtime for both sides")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=os.path.join(OUTDIR, "locator_parity_v2603.json"))
    ap.add_argument("--log", default=os.path.join(OUTDIR, "locator_parity.log"))
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    queries, rel, docs, needed = qp.load_coreb(args.limit)
    n_tree = sum(len(files) for _b, _d, files in os.walk(args.tree))
    print(
        f"coreb: {len(queries)} queries, {len(docs)} docs in parquet, "
        f"{len(needed)} staged, {n_tree} files in the tree",
        flush=True,
    )
    if n_tree != len(needed):
        print(
            f"WARNING: tree has {n_tree} files, staging wanted {len(needed)} — not the "
            "banked shape",
            flush=True,
        )
    print(f"dry-run parse: q[0]={queries[0]['query_id']!r} "
          f"{queries[0]['query'][:70]!r}", flush=True)

    banked: dict[str, Any] = {}
    if os.path.isfile(BANKED):
        banked = json.load(open(BANKED)).get("arms", {})

    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_SOCKET"] = args.socket
    env["PYTHONPATH"] = REPO

    result: dict[str, Any] = {
        "limit": args.limit,
        "k": args.k,
        "runtime": args.runtime,
        "tree": args.tree,
        "socket": args.socket,
        "tree_files": n_tree,
        "arms": {},
    }
    started = time.time()
    with open(args.log, "w") as log:
        log.write(f"socket={args.socket} tree={args.tree} runtime={args.runtime}\n")
        for arm in [a for a in args.arms.split(",") if a]:
            t0 = time.time()
            raw = run_arm(
                arm=arm,
                binary=args.binary,
                tree=args.tree,
                queries=queries,
                rel=rel,
                env=env,
                k=args.k,
                runtime=args.runtime,
                timeout=args.timeout,
                log=log,
            )
            summary = summarise(raw["rows"])
            summary["wall_s"] = round(time.time() - t0, 1)
            summary["banked"] = {
                kk: banked[arm][kk]
                for kk in ("found10", "top1", "n")
                if arm in banked and kk in banked[arm]
            }
            result["arms"][arm] = {"summary": summary, "queries": raw["rows"]}
            json.dump(result, open(args.out, "w"), indent=1)
            print(
                f"\n[{arm}] binary {summary['binary']['found10']}/{summary['n']} found, "
                f"{summary['binary']['top1']}/{summary['n']} top1 | "
                f"port {summary['port']['found10']}/{summary['n']}, "
                f"{summary['port']['top1']}/{summary['n']} | "
                f"identical {summary['identical']}/{summary['n']} | "
                f"pairs mean {summary['pairs_binary']['mean']} | "
                f"{summary['wall_s']}s",
                flush=True,
            )

    print("\n=== three-arm table (doc-group, found@10 / top-1) ===")
    print(f"{'arm':12s} {'port':>10s} {'binary':>10s} {'banked':>10s} "
          f"{'pairs(b/p)':>14s} {'identical':>10s}")
    for arm in [a for a in args.arms.split(",") if a]:
        s = result["arms"][arm]["summary"]
        bk = s["banked"]
        bk_s = f"{bk.get('found10', '?')}/{bk.get('top1', '?')}" if bk else "-"
        print(
            f"{arm:12s} "
            f"{str(s['port']['found10']) + '/' + str(s['port']['top1']):>10s} "
            f"{str(s['binary']['found10']) + '/' + str(s['binary']['top1']):>10s} "
            f"{bk_s:>10s} "
            f"{str(s['pairs_binary']['mean']) + '/' + str(s['pairs_port']['mean']):>14s} "
            f"{str(s['identical']) + '/' + str(s['n']):>10s}"
        )
    print(f"\nwall {round(time.time() - started, 1)}s; wrote {args.out}")
    for arm in [a for a in args.arms.split(",") if a]:
        s = result["arms"][arm]["summary"]
        if s["differing"] or s["failed"]:
            print(
                f"{arm}: differing {s['differing']}, failed {s['failed']}, "
                f"found@10 only-binary {s['found10_only_binary']} "
                f"only-port {s['found10_only_port']}, "
                f"top1 only-binary {s['top1_only_binary']} "
                f"only-port {s['top1_only_port']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
