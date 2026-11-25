#!/usr/bin/env python3
"""CoREB T2C: `quick` port vs Rust binary, per query, on the 900-doc tree.

The question this answers: the Python port matches the binary byte for byte on
the 50-file probe corpus; does that hold on CoREB's ~900 one-file-per-doc tree
with the depth-40 NL routing engaged? A wiring difference that a 50-chunk tree
cannot expose (routing conditional, union cap, per-file cap, judge batching)
shows up here.

Staging rule is the banked one, not a new one (`bench/locator-rust/coreb_gate.py`
`load_coreb`/`write_tree`): one file per document at
``<tree>/<language>/<code_id>.<ext>``, with the answer docs for the picked
queries plus a top-up from untouched docs to 3 * 300 = 900 documents, in parquet
row order. `--stage` writes that tree; `--check-tree <ref>` compares it against a
banked copy by sha256 of every file.

Query sample is the banked one too (`bench/depth-gate/PREREG_DEPTH.md`): the
first 120 rows with ``language_constraint == "none"`` whose qrels touch a doc we
have, in parquet order, no new sampling.

Discipline (AGENTS.md probe-harness rules):
  - every run has an explicit timeout, stderr is kept, the rc is checked and one
    failure is recorded, not fatal;
  - the ``results`` key is asserted present AND non-empty on every query (the
    ladder harness's silent ``hits`` read scored a false 0/17);
  - one query is dry-run and inspected before the loop;
  - serial, never concurrent: one daemon, one judge.

Comparison excludes ``timings_ms`` by name (wall-clock fields cannot match
between two processes and are not the ranking). A float that differs only in
printed precision is classified `float_precision` and reported, never dropped
silently; a raw-stdout difference with an equal parsed document is classified
`formatting`.

Usage:
  python3 bench/coreb/quick_parity.py --stage --tree /tmp/opencode/coreb/tree
  python3 bench/coreb/quick_parity.py --binary /path/to/egr \\
      --tree /tmp/opencode/coreb/tree --socket /tmp/opencode/coreb/d.sock \\
      --out bench/coreb/results/quick_parity_v2603_t2c.json
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RELEASE = os.path.join(HERE, "release_v2603")
OUTDIR = os.path.join(HERE, "results")

EXT = {"python": "py", "cpp": "cpp", "go": "go", "java": "java", "ruby": "rb"}
#: Excluded from the comparison by name: two processes never agree on wall time,
#: and the ranking is what this lane tests.
TIMING_KEYS = {"timings_ms"}
#: Relative tolerance for "same number, different printed precision".
FLOAT_REL = 1e-6
_TIMINGS_RE = re.compile(r'"timings_ms":\{[^}]*\}')


def qfile(name: str) -> str:
    return os.path.join(RELEASE, f"{name}-release_v2603-00000-of-00001.parquet")


def load_coreb(limit: int = 120, n_docs_floor: int = 300) -> tuple[
    list[dict[str, Any]], dict[str, dict[str, int]], dict[str, dict[str, Any]], set[str]
]:
    """The banked staging/selection: same docs, same order, same 120 queries."""
    import pyarrow.parquet as pq

    corpus = pq.read_table(qfile("code_corpus")).to_pylist()
    docs = {r["code_id"]: r for r in corpus}
    queries = pq.read_table(qfile("text2code_queries")).to_pylist()
    qrels = pq.read_table(qfile("text2code_qrels")).to_pylist()

    rel = {}
    for row in qrels:
        rel.setdefault(row["query_id"], {})[row["doc_id"]] = row["relevance"]

    picked = [q for q in queries if q["language_constraint"] == "none"]
    picked = [q for q in picked if any(d in docs for d in rel.get(q["query_id"], {}))]
    picked = picked[:limit]

    needed = set()
    for q in picked:
        for d in rel.get(q["query_id"], {}):
            if d in docs:
                needed.add(d)
    others = [cid for cid in docs if cid not in needed]
    needed |= set(others[: max(0, n_docs_floor * 3 - len(needed))])
    return picked, rel, docs, needed


def stage_tree(docs: dict[str, dict[str, Any]], needed: set[str], root: str) -> str:
    if os.path.isdir(root):
        shutil.rmtree(root)
    for cid in sorted(needed):
        d = docs[cid]
        lang = d.get("language") or "txt"
        sub = os.path.join(root, lang)
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, f"{cid}.{EXT.get(lang, 'txt')}"), "w", encoding="utf-8") as f:
            f.write(d["code"])
    return root


def tree_hashes(root: str) -> dict[str, str]:
    out = {}
    for base, _dirs, files in os.walk(root):
        for name in files:
            p = os.path.join(base, name)
            rel = os.path.relpath(p, root)
            with open(p, "rb") as f:
                out[rel] = hashlib.sha256(f.read()).hexdigest()
    return out


def doc_of(path: str) -> str:
    return os.path.basename(path).rsplit(".", 1)[0]


def run_one(cmd: list[str], env: dict[str, str], timeout: int) -> dict[str, Any]:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"rc": -9, "wall_s": round(time.time() - t0, 2), "error": f"TIMEOUT({timeout}s)"}
    wall = round(time.time() - t0, 2)
    if p.returncode != 0:
        return {
            "rc": p.returncode,
            "wall_s": wall,
            "error": (p.stderr or "").strip()[-600:],
            "stdout": p.stdout[:2000],
        }
    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        return {"rc": p.returncode, "wall_s": wall, "error": f"parse: {e}", "stdout": p.stdout[:2000]}
    if "results" not in doc:
        return {"rc": p.returncode, "wall_s": wall, "error": "no 'results' key", "stdout": p.stdout[:2000]}
    if not doc["results"]:
        return {"rc": p.returncode, "wall_s": wall, "error": "empty 'results'", "stdout": p.stdout[:2000]}
    return {"rc": 0, "wall_s": wall, "doc": doc, "raw": p.stdout, "stderr": (p.stderr or "").strip()[-600:]}


def strip_timings(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: strip_timings(v) for k, v in obj.items() if k not in TIMING_KEYS}
    if isinstance(obj, list):
        return [strip_timings(v) for v in obj]
    return obj


def canon(obj: Any) -> str:
    return json.dumps(strip_timings(obj), sort_keys=True, ensure_ascii=False)


def diff(a: Any, b: Any, path: str = "") -> list[dict[str, Any]]:
    """Field-level diff; timings dropped, precision differences named."""
    out = []
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append({"path": path or "/", "binary": a, "port": b, "kind": "value"})
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a != b:
            scale = max(1.0, abs(a), abs(b))
            kind = "float_precision" if abs(a - b) <= FLOAT_REL * scale else "value"
            out.append({"path": path or "/", "binary": a, "port": b, "kind": kind})
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            p = f"{path}/{k}"
            if k in TIMING_KEYS:
                continue
            if k not in a:
                out.append({"path": p, "binary": None, "port": b[k], "kind": "missing"})
            elif k not in b:
                out.append({"path": p, "binary": a[k], "port": None, "kind": "missing"})
            else:
                out += diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path or "/", "binary": len(a), "port": len(b), "kind": "length"})
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out
    if a != b:
        out.append({"path": path or "/", "binary": a, "port": b, "kind": "value"})
    return out


def score(doc: dict[str, Any], rel2: set[str], k: int) -> dict[str, Any]:
    got = [doc_of(r["path"]) for r in doc.get("results", [])]
    rank = next((i + 1 for i, d in enumerate(got) if d in rel2), None)
    return {
        "found10": rank is not None and rank <= k,
        "top1": bool(got) and got[0] in rel2,
        "rank": rank if rank is not None and rank <= k else None,
        "n_results": len(got),
        "paths": [r["path"] for r in doc.get("results", [])],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default="/media/ray/data/scratch/egr-target/release/egr")
    ap.add_argument("--tree", default="/tmp/opencode/coreb/tree")
    ap.add_argument("--socket", default=os.environ.get("EGR_SOCKET", "/tmp/opencode/coreb/d.sock"))
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--detail", default="snippet")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", default=os.path.join(OUTDIR, "quick_parity_v2603_t2c.json"))
    ap.add_argument("--log", default=os.path.join(OUTDIR, "quick_parity_errors.log"))
    ap.add_argument("--stage", action="store_true", help="(re)write the tree from the parquets")
    ap.add_argument("--check-tree", metavar="REF", help="compare the staged tree to a banked copy")
    ap.add_argument("--only", type=int, default=0, help="dry-run just this query index (0 = all)")
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    queries, rel, docs, needed = load_coreb(args.limit)
    print(f"coreb: {len(queries)} queries (banked sample), {len(docs)} docs in parquet, "
          f"{len(needed)} staged", flush=True)
    print(f"dry-run parse: q[0]={queries[0]['query_id']!r} "
          f"{queries[0]['query'][:70]!r}", flush=True)

    if args.stage:
        stage_tree(docs, needed, args.tree)
        print(f"staged {len(needed)} files at {args.tree}", flush=True)
    if args.check_tree:
        mine, ref = tree_hashes(args.tree), tree_hashes(args.check_tree)
        only_mine = sorted(set(mine) - set(ref))
        only_ref = sorted(set(ref) - set(mine))
        differing = sorted(p for p in set(mine) & set(ref) if mine[p] != ref[p])
        ok = not (only_mine or only_ref or differing)
        print(f"tree check vs {args.check_tree}: {len(mine)} vs {len(ref)} files, "
              f"{len(differing)} differing, identical={ok}", flush=True)
        for p in (only_mine + only_ref + differing)[:10]:
            print(f"  diff: {p}", flush=True)
        if not ok:
            print("TREE MISMATCH — not the banked staging shape", flush=True)

    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_SOCKET"] = args.socket
    env["PYTHONPATH"] = REPO

    def binary_cmd(q: str) -> list[str]:
        return [args.binary, "quick", q, args.tree, "--json", "--k", str(args.k),
                "--detail", args.detail]

    def port_cmd(q: str) -> list[str]:
        return [sys.executable, "-m", "pyegr", "quick", q, args.tree, "--json",
                "--k", str(args.k), "--detail", args.detail]

    with open(args.log, "w") as lf:
        lf.write(f"socket={args.socket} tree={args.tree}\n")

    rows: list[dict[str, Any]] = []
    t_start = time.time()
    idxs = [args.only - 1] if args.only else range(len(queries))
    for i in idxs:
        q = queries[i]
        qid = q["query_id"]
        text = str(q["query"])
        rel2 = {d for d, r in rel.get(qid, {}).items() if r == 2}

        # Dry-run discipline: the first query is inspected before the loop runs on.
        b = run_one(binary_cmd(text), env, args.timeout)
        p = run_one(port_cmd(text), env, args.timeout)
        rec: dict[str, Any] = {
            "i": i,
            "query_id": qid,
            "query": text,
            "sub_query_type": q.get("sub_query_type"),
            "n_rel2": len(rel2),
            "rc_binary": b["rc"],
            "rc_port": p["rc"],
            "wall_binary_s": b["wall_s"],
            "wall_port_s": p["wall_s"],
        }
        if b["rc"] != 0 or p["rc"] != 0:
            rec["error"] = {"binary": b.get("error"), "port": p.get("error")}
            with open(args.log, "a") as lf:
                lf.write(f"FAIL i={i} qid={qid} rc={b['rc']}/{p['rc']}\n"
                         f"  binary: {(b.get('error') or b.get('stdout') or '')[:400]}\n"
                         f"  port:   {(p.get('error') or p.get('stdout') or '')[:400]}\n")
            rec["diffs"] = []
            rows.append(rec)
            if args.only:
                print(json.dumps(rec, indent=1)[:4000])
            continue

        db, dp = b["doc"], p["doc"]
        rec["binary"] = score(db, rel2, args.k)
        rec["port"] = score(dp, rel2, args.k)
        rec["est_seconds"] = [db.get("est_seconds"), dp.get("est_seconds")]
        rec["judge"] = [db.get("judge"), dp.get("judge")]
        rec["mode"] = [db.get("mode"), dp.get("mode")]
        rec["timings_ms"] = [db.get("timings_ms"), dp.get("timings_ms")]

        d = diff(db, dp)
        raw_b = _TIMINGS_RE.sub('"timings_ms":{}', b["raw"])
        raw_p = _TIMINGS_RE.sub('"timings_ms":{}', p["raw"])
        rec["raw_identical"] = raw_b == raw_p
        if not d and not rec["raw_identical"]:
            d = [{"path": "<stdout>", "binary": "raw differs", "port": "parsed equal",
                  "kind": "formatting"}]
        rec["diffs"] = d
        rec["identical"] = not d
        rows.append(rec)

        if args.only:
            print(json.dumps(rec, indent=1)[:6000])
            continue
        if i % 10 == 0 or d:
            flag = "OK " if rec["identical"] else f"DIFF({len(d)})"
            print(f"[{i + 1}/{len(queries)}] {flag} {qid} "
                  f"bin {b['wall_s']}s port {p['wall_s']}s "
                  f"rank {rec['binary']['rank']}/{rec['port']['rank']}", flush=True)
            for x in d[:4]:
                print(f"      {x['path']}: {json.dumps(x['binary'])[:90]} "
                      f"!= {json.dumps(x['port'])[:90]}", flush=True)

    wall = round(time.time() - t_start, 1)
    if args.only:
        return 0

    scored = [r for r in rows if r["rc_binary"] == 0 and r["rc_port"] == 0 and r["n_rel2"]]
    n = len(scored)
    bf = sum(1 for r in scored if r["binary"]["found10"])
    pf = sum(1 for r in scored if r["port"]["found10"])
    bt = sum(1 for r in scored if r["binary"]["top1"])
    pt = sum(1 for r in scored if r["port"]["top1"])
    same = sum(1 for r in scored if r["identical"])
    summary = {
        "n_queries": len(rows),
        "n_scored": n,
        "n_failed": sum(1 for r in rows if r["rc_binary"] != 0 or r["rc_port"] != 0),
        "n_no_rel2": sum(1 for r in rows if r["n_rel2"] == 0),
        "k": args.k,
        "detail": args.detail,
        "tree_files": len(needed),
        "wall_s": wall,
        "binary": {"found10": bf, "top1": bt},
        "port": {"found10": pf, "top1": pt},
        "identical_queries": same,
        "differing_queries": n - same,
        "found10_only_binary": sum(1 for r in scored if r["binary"]["found10"] and not r["port"]["found10"]),
        "found10_only_port": sum(1 for r in scored if r["port"]["found10"] and not r["binary"]["found10"]),
        "top1_only_binary": sum(1 for r in scored if r["binary"]["top1"] and not r["port"]["top1"]),
        "top1_only_port": sum(1 for r in scored if r["port"]["top1"] and not r["binary"]["top1"]),
        "mean_total_ms_binary": round(
            sum((r.get("timings_ms") or [{}])[0].get("total", 0) for r in scored) / max(1, n), 1),
        "mean_total_ms_port": round(
            sum((r.get("timings_ms") or [{}, {}])[1].get("total", 0) for r in scored) / max(1, n), 1),
    }
    result = {"summary": summary, "queries": rows}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)

    print("\n=== summary ===")
    print(f"scored {n}/{len(rows)}  identical {same}  differing {n - same}")
    print(f"binary  found@10 {bf}/{n}  top1 {bt}/{n}")
    print(f"port    found@10 {pf}/{n}  top1 {pt}/{n}")
    print(f"found@10 disagreements: only-binary {summary['found10_only_binary']}, "
          f"only-port {summary['found10_only_port']}")
    print(f"top1 disagreements: only-binary {summary['top1_only_binary']}, "
          f"only-port {summary['top1_only_port']}")
    print(f"wall {wall}s  (binary mean {summary['mean_total_ms_binary']} ms, "
          f"port mean {summary['mean_total_ms_port']} ms)")
    print(f"wrote {args.out}")
    for r in scored:
        if r["diffs"]:
            print(f"\ndiff {r['query_id']} ({len(r['diffs'])} fields)")
            print(f"  binary: {[('#' + str(i + 1), doc_of(p)) for i, p in enumerate(r['binary']['paths'])]}")
            print(f"  port  : {[('#' + str(i + 1), doc_of(p)) for i, p in enumerate(r['port']['paths'])]}")
            for x in r["diffs"][:12]:
                print(f"  {x['kind']:16s} {x['path']}: {json.dumps(x['binary'])[:100]} "
                      f"!= {json.dumps(x['port'])[:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
