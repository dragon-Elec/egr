#!/usr/bin/env python3
"""Does a knob change WHICH BYTES `quick --json` emits? Prove it query by query.

The `EGR_CONTEXT`/`EGR_CONTEXT_LEGS` arms must leave the shipped path alone when
they are unset/`off`, and "0/50 envelopes differ" has to be a comparison of the
real documents, not of ranks. This runs the same 50 probe queries (and the same
120 CoREB queries) under two env sets and diffs every envelope with
`timings_ms` removed -- wall times move between runs by design; nothing else may.

    python3 bench/stage1/envelope_parity.py --corpus probe
    python3 bench/stage1/envelope_parity.py --corpus coreb \
        --b EGR_CONTEXT=path+title --b EGR_CONTEXT_LEGS=static

Reuses `arm.py`'s corpus loaders, so the query set and the tree are the banked
ones, never a new sample.
"""

from __future__ import annotations

import argparse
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
SOCKET = os.environ.get("EGR_SOCKET", "/tmp/opencode/stage1/d.sock")
DETAIL = "snippet"
#: The probe denominator needs rank >= 40 to tell "ranked 31" from "not a
#: candidate"; CoREB's gate is top-10 as banked.
K = {"probe": 40, "coreb": 10}


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ARM = _load(HERE / "arm.py", "stage1_arm")


def env_for(knobs: list[str], base: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    for kv in knobs:
        key, sep, value = kv.partition("=")
        if not sep:
            raise SystemExit(f"--a/--b want KEY=VALUE, got {kv!r}")
        if value == "":
            env.pop(key, None)
        else:
            env[key] = value
    return env


def run(query: str, tree: str, env: dict[str, str], timeout: int,
        k: int) -> dict[str, Any]:
    argv = [str(ROOT / "egr"), "quick", query, tree, "--json", "--k", str(k),
            "--detail", DETAIL]
    try:
        p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"rc": -9, "error": f"TIMEOUT({timeout}s)"}
    if p.returncode != 0:
        return {"rc": p.returncode, "error": (p.stderr or p.stdout).strip()[-500:]}
    doc = json.loads(p.stdout)
    doc.pop("timings_ms", None)
    return {"rc": 0, "doc": doc}


def diff_keys(a: Any, b: Any, path: str = "") -> list[str]:
    """First-level paths where two envelopes disagree (kept shallow on purpose)."""
    if type(a) is not type(b):
        return [f"{path}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                out.extend(diff_keys(a[k], b[k], f"{path}/{k}"))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: len {len(a)} != {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out.extend(diff_keys(x, y, f"{path}[{i}]"))
        return out
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=("probe", "coreb"), required=True)
    ap.add_argument("--a", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--b", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--limit", type=int, default=120)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    k = K[args.corpus]

    base = dict(os.environ)
    base.pop("ORT_DYLIB_PATH", None)
    base["EGR_SOCKET"] = SOCKET
    env_a, env_b = env_for(args.a, base), env_for(args.b, base)

    if args.corpus == "probe":
        work, tree = ARM.probe_rows(), str(ROOT / "probe" / "corpus")
    else:
        work, _rel, tree = ARM.coreb_rows(args.limit)

    print(f"# {args.corpus}: {len(work)} queries, a={args.a or '{}'} b={args.b or '{}'}",
          flush=True)
    # Dry run on one query, both sides, before the full sweep.
    first = work[0]
    ra = run(first["query"], tree, env_a, args.timeout, k)
    rb = run(first["query"], tree, env_b, args.timeout, k)
    if ra["rc"] or rb["rc"]:
        raise SystemExit(f"dry run failed: a={ra.get('error')} b={rb.get('error')}")
    print(f"# dry run i={first['i']} diffs={diff_keys(ra['doc'], rb['doc'])}", flush=True)

    dirs: list[dict[str, Any]] = []
    t0 = time.time()
    for item in work:
        ra = run(item["query"], tree, env_a, args.timeout, k)
        rb = run(item["query"], tree, env_b, args.timeout, k)
        if ra["rc"] or rb["rc"]:
            dirs.append({"i": item["i"], "query": item["query"],
                         "error_a": ra.get("error"), "error_b": rb.get("error")})
            print(f"! run failed i={item['i']}", flush=True)
            continue
        d = diff_keys(ra["doc"], rb["doc"])
        if d:
            dirs.append({"i": item["i"], "query": item["query"], "diffs": d[:5]})
            print(f"! i={item['i']} {item['query'][:50]!r}: {d[:3]}", flush=True)

    out = HERE / "results" / f"parity-{args.corpus}.json"
    out.write_text(json.dumps({
        "corpus": args.corpus, "k": k, "a": args.a, "b": args.b,
        "n_queries": len(work), "n_differing": len(dirs),
        "wall_s": round(time.time() - t0, 1), "differing": dirs,
    }, indent=1))
    print(f"\n{len(work) - len(dirs)}/{len(work)} envelopes identical; "
          f"{len(dirs)} differ. wrote {out}")
    return 0 if not dirs else 1


if __name__ == "__main__":
    raise SystemExit(main())
