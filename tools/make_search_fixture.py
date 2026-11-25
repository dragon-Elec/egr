#!/usr/bin/env python3
"""Regenerate the committed `search` fixture index and its golden JSON.

The fixture index is built by `tests/fixture_data.py` (no binary, no indexer).
The golden is the ORACLE's output: this script copies the built index to
`<tmp>/egr/`, runs `egr search --json` for every declared case and stores the
result with the fields this lane does not port removed (`stale`,
`indexed_mtime`, `timings_ms`).

Usage:
    python3 tools/make_search_fixture.py [--egr PATH]

`--egr` defaults to `$EGR_BIN`, then to the release binary of the source
checkout. Nothing here is needed at test time; the artifacts are committed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.fixture_data import (  # noqa: E402
    CASES,
    FIXTURE_DIR,
    FIXTURE_EXPECTED,
    FIXTURE_INDEX,
    build_index,
)

DEFAULT_EGR = Path(
    "/media/ray/data/maintainance/basic-RE/egr/target/release/egr"
)


def run_case(egr: Path, root: Path, case: dict[str, object]) -> dict[str, object]:
    k = int(case.get("k", 10))
    per_file = int(case.get("per_file", 3))
    detail = str(case.get("detail", "paths"))
    cmd = [
        str(egr),
        "search",
        str(case["query"]),
        "--root",
        str(root),
        "--json",
        "--embedder",
        "stub",
        "--no-daemon",
        "--k",
        str(k),
        "--per-file",
        str(per_file),
        "--detail",
        detail,
    ]
    if "vector_weight" in case:
        cmd += ["--vector-weight", str(case["vector_weight"])]
    if "lexical_weight" in case:
        cmd += ["--lexical-weight", str(case["lexical_weight"])]
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise SystemExit(
            f"oracle failed for {case['query']!r}: {proc.stdout}{proc.stderr}"
        )
    payload = json.loads(proc.stdout)
    for hit in payload["results"]:
        hit.pop("stale", None)
        hit.pop("indexed_mtime", None)
    payload.pop("timings_ms", None)
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egr", default=os.environ.get("EGR_BIN", str(DEFAULT_EGR)))
    args = ap.parse_args()
    egr = Path(args.egr)
    if not egr.is_file():
        raise SystemExit(f"oracle binary not found: {egr}")

    build_index(FIXTURE_INDEX)
    cases: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="egr-fixture-") as td:
        root = Path(td)
        shutil.copytree(FIXTURE_INDEX, root / "egr")
        for case in CASES:
            record: dict[str, object] = {
                "query": case["query"],
                "k": int(case.get("k", 10)),
                "per_file": int(case.get("per_file", 3)),
                "detail": str(case.get("detail", "paths")),
                "vector_weight": float(case.get("vector_weight", 1.0)),
                "lexical_weight": float(case.get("lexical_weight", 1.0)),
                "result": run_case(egr, root, case),
            }
            cases.append(record)
            print(f"  {record['query']!r} k={record['k']} -> "
                  f"{len(record['result']['results'])} hits")  # type: ignore[index]
    payload = {
        "generator": "tools/make_search_fixture.py",
        "oracle": str(egr),
        "note": "stale/indexed_mtime/timings_ms stripped; fixture paths are relative",
        "cases": cases,
    }
    FIXTURE_EXPECTED.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {FIXTURE_EXPECTED} ({len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
