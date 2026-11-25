#!/usr/bin/env python3
"""Record the Rust oracle's `search --json` for the first N probe queries.

The Python `search` gate is a field-level parity check against these bytes, so
the fixture has to come from the oracle, not from a re-implementation. Paths in
the recorded payload are the oracle index's absolute chunk paths, which is why
the consuming test skips itself when that tree is absent.

Usage (from the repo root):

    python3 tools/make_search_cli_golden.py --index /tmp/opencode/oracle2/idx

The index must already exist and be stub-256, because these queries are the
stub-model gate (hash-seeded vectors are deterministic and meaningless as
quality — exactly what a fixture wants).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROBE = REPO / "probe" / "queries.tsv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="an existing index root")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--egr", default="/media/ray/data/maintainance/basic-RE/egr/target/release/egr")
    ap.add_argument(
        "--out", default=str(REPO / "tests" / "fixtures" / "search_cli" / "oracle2_10.json")
    )
    args = ap.parse_args()

    rows = [
        line.split("\t")
        for line in PROBE.read_text().splitlines()[1:]
        if line.strip()
    ]
    queries = [row[2] for row in rows[: args.count]]
    if len(queries) < args.count:
        raise SystemExit(f"probe has only {len(queries)} queries")

    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    cases = []
    for query in queries:
        proc = subprocess.run(
            [args.egr, "search", query, "--root", args.index, "--json",
             "--embedder", "stub"],
            capture_output=True, text=True, env=env, timeout=120,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"{query!r}: exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}\n")
            raise SystemExit("oracle run failed")
        payload = json.loads(proc.stdout)
        payload.pop("timings_ms", None)  # stage timers are not ported
        cases.append({"query": query, "result": payload})

    version = subprocess.run(
        [args.egr, "--version"], capture_output=True, text=True, env=env
    ).stdout.strip()
    document = {
        "oracle": version,
        "captured": "2026-11-25",
        "index": str(args.index),
        "embedder": "stub",
        "note": (
            "`egr search <query> --root <index> --json --embedder stub` output for "
            "the first probe queries, with timings_ms removed. The Python front end "
            "must match query/k/files/suppressed_same_file and, per hit, "
            "rank/path/line/line_end/legs/cosine/bm25/rrf/stale/indexed_mtime."
        ),
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(cases)} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
