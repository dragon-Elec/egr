#!/usr/bin/env python3
"""One arm = one knob, one corpus, one JSON. The tool every stage-1 arm runs through.

    python3 bench/stage1/arm.py --name baseline --corpus probe --k 10
    python3 bench/stage1/arm.py --name judge2 --corpus probe --knob EGR_JUDGE_PER_FILE=2

Both corpora reuse the committed labellers, never a new one:

* `probe` — `probe/queries.tsv` (stratum, category, query, expected_path) and
  `bench/window-locator/metrics.py` `summarize` (the committed definition: a
  query whose expected file is absent from the candidate set is NOT scored;
  the denominator is reported as `n_scored`).
* `coreb` — `bench/coreb/quick_parity.py` `load_coreb` / `stage_tree` / `score`
  (rel=2 qrels, doc id = basename without extension, 120-query banked sample).

Every record is a real `./egr quick --json` subprocess. Exit codes are checked
per run, stderr is kept to `<name>.log`, and the first query is printed and
inspected before the loop (AGENTS.md harness discipline).

Attribution guard: the result embeds an env manifest (sorted `EGR_*` plus the
handful of variables that decide model/cache roots). Writing a result over an
existing name whose manifest differs is refused unless `--force`, because an
arm that silently swapped the baseline's env is not an arm.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTDIR = HERE / "results"
PROBE_TSV = ROOT / "probe" / "queries.tsv"
PROBE_CORPUS = ROOT / "probe" / "corpus"
COREB_DIR = ROOT / "bench" / "coreb"
#: `--detail paths` is presentation only; snippet is the banked shape.
DETAIL = "snippet"
#: The probe denominator needs a rank wide enough to separate "ranked 31" from
#: "never a candidate" (the union cap is 40), so probe always executes at k>=40.
PROBE_K_FLOOR = 40
#: Env that decides WHICH models and cache the daemon uses. EGR_* is included
#: wholesale, because a knob is an EGR_* variable or it is not a knob.
ENV_EXTRA = ("PYTHONPATH", "VK_ICD_FILENAMES", "XDG_CACHE_HOME")


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


METRICS = _load(ROOT / "bench" / "window-locator" / "metrics.py", "wl_metrics")
COREB = _load(COREB_DIR / "quick_parity.py", "coreb_parity")


def env_manifest(env: dict[str, str], knobs: dict[str, str]) -> dict[str, str]:
    keys = sorted(k for k in env if k.startswith("EGR_")) + [k for k in ENV_EXTRA if k in env]
    return {k: env[k] for k in keys} | {k: v for k, v in knobs.items() if k not in env}


def manifest_hash(manifest: dict[str, str]) -> str:
    blob = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def probe_rows() -> list[dict[str, Any]]:
    out = []
    for line in PROBE_TSV.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        stratum, _category, query, expect = line.split("\t")
        out.append({"i": len(out), "query": query, "stratum": stratum,
                    "targets": [t for t in expect.split("|") if t]})
    assert len(out) == 50, f"probe/queries.tsv schema drift: {len(out)} rows"
    return out


def run_one(argv: list[str], env: dict[str, str], timeout: int) -> dict[str, Any]:
    t0 = time.time()
    try:
        p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"rc": -9, "wall_s": round(time.time() - t0, 3),
                "error": f"TIMEOUT({timeout}s)"}
    wall = round(time.time() - t0, 3)
    if p.returncode != 0:
        return {"rc": p.returncode, "wall_s": wall,
                "error": (p.stderr or p.stdout).strip()[-700:]}
    try:
        doc = json.loads(p.stdout)
    except json.JSONDecodeError as e:
        return {"rc": 1, "wall_s": wall, "error": f"parse: {e}: {p.stdout[:300]}"}
    if not doc.get("results"):
        return {"rc": 1, "wall_s": wall, "error": "empty 'results'"}
    return {"rc": 0, "wall_s": wall, "doc": doc, "stderr": (p.stderr or "").strip()[-700:]}


def best_rank(paths: list[str], targets: list[str], key=str.endswith) -> int | None:
    """Best 1-based rank of an expected file.

    Callers pass the committed matcher, not a new one: probe labels are paths
    (`lib/retry.rs`) matched by suffix; CoREB labels are code ids matched by
    `quick_parity.doc_of` (basename minus extension), because a suffix test
    against `code_v2601_00019` never matches `code_v2601_00019.py`.
    """
    best = None
    for i, path in enumerate(paths):
        if any(key(path, t) for t in targets) and (best is None or i + 1 < best):
            best = i + 1
    return best


def coreb_rows(limit: int) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]], str]:
    queries, rel, docs, needed = COREB.load_coreb(limit)
    tree = Path(os.environ.get("EGR_COREB_TREE", "/tmp/opencode/stage1/coreb-tree"))
    if not tree.is_dir():
        COREB.stage_tree(docs, needed, str(tree))
        print(f"staged {len(needed)} coreb files at {tree}", flush=True)
    n_files = sum(1 for _ in tree.rglob("*") if _.is_file())
    if n_files != len(needed):
        raise SystemExit(f"coreb tree has {n_files} files, staging wants {len(needed)}: "
                         f"{tree} is not the banked shape (delete it and rerun)")
    out = []
    for i, q in enumerate(queries):
        qid = q["query_id"]
        rel2 = {d for d, r in rel.get(qid, {}).items() if r == 2}
        if not rel2:
            continue
        out.append({"i": i, "query": str(q["query"]), "stratum": q.get("sub_query_type") or "?",
                    "targets": sorted(rel2), "qid": qid})
    return out, rel, str(tree)


def summarize(ranks: list[int | None]) -> dict[str, Any]:
    m = METRICS.summarize([{"best_rank": r} for r in ranks])
    n = m["n"]
    hits = m.get("hits", {"rec10": 0, "top1": 0, "top3": 0})
    return {
        "n_scored": n, "n_total": m["n_total"],
        "found@10": f"{hits['rec10']}/{n}", "found@10_rate": round(m["rec10"], 4),
        "top-1": f"{hits['top1']}/{n}", "top-1_rate": round(m["top1"], 4),
        "top-3": f"{hits['top3']}/{n}", "mrr": round(m["mrr"], 4),
    }


def by_stratum(records: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[int | None]] = {}
    for r in records:
        groups.setdefault(str(r["stratum"]), []).append(r.get("rank"))
    return {k: summarize(v) for k, v in sorted(groups.items())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--corpus", choices=("probe", "coreb"), required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--knob", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--arg", action="append", default=[], metavar="FLAG",
                    help="extra argv after the fixed template, e.g. --arg --static-depth "
                         "--arg 500")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--binary", default=str(ROOT / "egr"))
    ap.add_argument("--socket", default=os.environ.get("EGR_SOCKET",
                                                       "/tmp/opencode/stage1/d.sock"))
    ap.add_argument("--limit", type=int, default=120, help="coreb query cap")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--force", action="store_true", help="overwrite a different-env result")
    args = ap.parse_args()

    knobs: dict[str, str] = {}
    for kv in args.knob:
        key, sep, value = kv.partition("=")
        if not sep or not key.startswith("EGR_"):
            raise SystemExit(f"--knob wants EGR_KEY=VALUE, got {kv!r}")
        knobs[key] = value

    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_SOCKET"] = args.socket
    env.update(knobs)
    manifest = env_manifest(env, knobs)
    mhash = manifest_hash(manifest)
    out_path = OUTDIR / f"{args.name}.json"
    log_path = OUTDIR / f"{args.name}.log"
    OUTDIR.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not args.force:
        old = json.loads(out_path.read_text()).get("env", {})
        if old.get("manifest_hash") != mhash:
            raise SystemExit(
                f"refusing to overwrite {out_path}: recorded env manifest "
                f"{old.get('manifest_hash')} != this arm's {mhash}. "
                f"Different knobs need a different --name (or --force if you mean it).")

    # Runtime attribution: which residents does the daemon hold RIGHT NOW?
    sys.path.insert(0, str(ROOT))
    from pathlib import Path as _P

    from pyegr.daemon import Daemon

    residents: list[dict[str, str]] = []
    try:
        ping = Daemon(_P(args.socket)).ping()
        residents = [{"model_id": r.model_id, "runtime": r.runtime} for r in ping.residents]
    except Exception as e:  # noqa: BLE001 - recorded, never fatal: a cold arm spawns one
        residents = [{"error": f"{type(e).__name__}: {e}"}]

    k_exec = max(args.k, PROBE_K_FLOOR) if args.corpus == "probe" else args.k
    if args.corpus == "probe":
        work, tree = probe_rows(), str(PROBE_CORPUS)
    else:
        work, _rel, tree = coreb_rows(args.limit)

    def argv_for(query: str) -> list[str]:
        return [args.binary, "quick", query, tree, "--json", "--k", str(k_exec),
                "--detail", DETAIL, *args.arg]

    print(f"# arm {args.name}: {args.corpus}, {len(work)} queries, k_exec={k_exec}, "
          f"knobs={knobs or '{}'}, socket={args.socket}", flush=True)
    print(f"# residents: {residents}", flush=True)

    # Dry run: one query, inspected before the other N-1.
    first = run_one(argv_for(work[0]["query"]), env, args.timeout)
    if first["rc"] != 0:
        raise SystemExit(f"dry run FAILED rc={first['rc']}: {first.get('error')}")
    matcher = str.endswith if args.corpus == "probe" else lambda p, t: COREB.doc_of(p) == t
    paths0 = [r["path"] for r in first["doc"]["results"]]
    print(f"# dry run idx={work[0]['i']} rank={best_rank(paths0, work[0]['targets'], matcher)} "
          f"total_ms={first['doc']['timings_ms']['total']} "
          f"via_daemon={first['doc']['timings_ms']['via_daemon']}", flush=True)

    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    with open(log_path, "w") as log:
        log.write(f"arm={args.name} corpus={args.corpus} tree={tree} "
                  f"knobs={json.dumps(knobs, sort_keys=True)} socket={args.socket}\n")
        for item in work:
            runs = []
            rec: dict[str, Any] = {"i": item["i"], "query": item["query"],
                                   "stratum": item["stratum"], "targets": item["targets"]}
            for rep in range(args.repeat):
                r = run_one(argv_for(item["query"]), env, args.timeout)
                runs.append(r)
                log.write(f"--- i={item['i']} rep={rep} rc={r['rc']} "
                          f"wall={r['wall_s']}s\n{(r.get('stderr') or '')}\n")
                if r["rc"] != 0:
                    log.write(f"    error: {r.get('error')}\n")
            good = [r for r in runs if r["rc"] == 0]
            if not good:
                failures.append({"i": item["i"], "query": item["query"],
                                 "error": runs[0].get("error")})
                rec.update({"rank": None, "found": False, "error": runs[0].get("error")})
                records.append(rec)
                continue
            docs = [r["doc"] for r in good]
            pathlists = [[x["path"] for x in d["results"]] for d in docs]
            rec["rank"] = best_rank(pathlists[0], item["targets"], matcher)
            rec["found"] = rec["rank"] is not None and rec["rank"] <= 10
            rec["paths"] = [p for p in pathlists[0][:k_exec]]
            rec["wall_s"] = [r["wall_s"] for r in good]
            rec["total_ms"] = [d["timings_ms"]["total"] for d in docs]
            rec["via_daemon"] = [d["timings_ms"].get("via_daemon") for d in docs]
            rec["judge_pairs"] = [d["timings_ms"].get("judge_pairs") for d in docs]
            rec["judge"] = docs[0].get("judge")
            rec["mode"] = docs[0].get("mode")
            if len(pathlists) > 1:
                rec["deterministic"] = all(p == pathlists[0] for p in pathlists[1:])
            records.append(rec)
            if rec.get("deterministic") is False:
                print(f"! nondeterministic ranking at i={item['i']}", flush=True)

    scored = [r for r in records if r.get("rank") is not None]
    # A query whose answer never appears is a candidate-set miss, reported, not
    # silently dropped from the denominator (metrics.py's contract).
    unranked = [r["i"] for r in records if r.get("rank") is None and not r.get("error")]
    summary = summarize([r.get("rank") for r in records])
    summary.update({
        "n_failed": len(failures),
        "n_ranked": len(scored),
        "unranked_idx": unranked,
        "via_daemon": sum(1 for r in records for v in r.get("via_daemon", []) if v),
        "n_runs": sum(len(r.get("wall_s", [])) for r in records),
        "mean_wall_s": round(sum(sum(r["wall_s"]) for r in records if r.get("wall_s"))
                             / max(1, sum(len(r["wall_s"]) for r in records)), 3),
        "mean_total_ms": round(sum(sum(r["total_ms"]) for r in records if r.get("total_ms"))
                               / max(1, sum(len(r["total_ms"]) for r in records)), 1),
        "judge_pairs_total": sum(sum(r["judge_pairs"]) for r in records if r.get("judge_pairs")),
        "nondeterministic_idx": [r["i"] for r in records if r.get("deterministic") is False],
        "by_stratum": by_stratum(records),
    })

    git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    result = {
        "name": args.name,
        "corpus": args.corpus,
        "k": args.k,
        "k_exec": k_exec,
        "detail": DETAIL,
        "tree": tree,
        "argv": {"binary": args.binary,
                 "template": ["quick", "<query>", tree, "--json", "--k", str(k_exec),
                              "--detail", DETAIL, *args.arg]},
        "knobs": knobs,
        "env": {"manifest": manifest, "manifest_hash": mhash,
                "residents_at_start": residents},
        "git": {"commit": git, "dirty": bool(subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            capture_output=True, text=True).stdout.strip())},
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": summary,
        "failures": failures,
        "queries": records,
    }
    out_path.write_text(json.dumps(result, indent=1))

    print(f"\n=== {args.name} ({args.corpus}) ===")
    print(json.dumps(summary, indent=1))
    print(f"wrote {out_path}")
    for f in failures:
        print(f"FAIL {f}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
