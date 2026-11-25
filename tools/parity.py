"""Run every parity suite and print where the port stands.

One command, because the answer to "is the port still faithful?" was spread over
a dozen test files and got re-derived by hand each time.

Each suite is a gate: it compares the Python layer against the shipped Rust binary
(or a committed golden captured from it). A suite that cannot run says SKIP with
the reason rather than vanishing.

    python tools/parity.py              # all suites
    python tools/parity.py search drop  # only suites whose name matches

Exit code: 0 when every suite that ran passed and none failed.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: suite name -> (pytest path, the gate it protects, the artifact it needs)
SUITES: dict[str, tuple[str, str, str]] = {
    "chunker": ("tests/test_chunker_parity.py", "chunk boundaries feed every number", "binary"),
    "ceremony": ("tests/test_ceremony_parity.py", "document text and the digest", "binary"),
    "store": ("tests/test_store_parity.py", "schema, FTS and the EGR2 file", "none"),
    "search": ("tests/test_search_parity.py", "vector scan, BM25, RRF, per-file cap", "binary"),
    "walk": ("tests/test_walk_parity.py", "the walk, its filters and the budget", "binary"),
    "identity": ("tests/test_identity.py", "the hashed model_id", "binary"),
    "index": ("tests/test_index_parity.py", "a written index equals the binary's", "binary"),
    "dryrun": ("tests/test_index_dryrun_parity.py", "the dry run predicts the real run", "binary"),
    "drop": ("tests/test_drop_parity.py", "removal and the vector rebuild", "binary"),
    "snippet": ("tests/test_snippet.py", "quote and locator", "none"),
    "verify": ("tests/test_verify_parity.py", "a citation against live bytes", "binary"),
    "quick-route": ("tests/test_quick_route.py", "routing, caps, threshold", "none"),
    "quick-assemble": ("tests/test_quick_assemble.py", "slices, per-file cap, envelope", "binary"),
    "cli": ("tests/test_cli_contract.py", "argv, exit codes, the error envelope", "binary"),
}

_PYTEST = re.compile(r"(\d+) passed|(\d+) failed|(\d+) skipped|(\d+) error")


@dataclass
class Result:
    name: str
    gate: str
    status: str = "?"
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    seconds: float = 0.0
    note: str = ""
    detail: list[str] = field(default_factory=list)


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _python() -> str:
    return sys.executable


def run_one(name: str, path: str, gate: str, needs: str) -> Result:
    res = Result(name=name, gate=gate)
    target = REPO / path
    if not target.is_file():
        res.status = "MISSING"
        res.note = f"{path} does not exist"
        return res
    env = dict(os.environ)
    exe = _binary()
    if needs == "binary" and exe is None:
        res.status = "SKIP"
        res.note = "no egr binary on PATH and $EGR_BIN unset"
        return res
    if exe:
        env["EGR_BIN"] = exe
    started = time.perf_counter()
    proc = subprocess.run(
        [_python(), "-m", "pytest", str(target), "--no-header"],
        capture_output=True, text=True, cwd=REPO, env=env, timeout=1800,
    )
    res.seconds = time.perf_counter() - started
    # No extra -q: pyproject already sets it, and a second one suppresses the
    # summary line this parser needs.
    tail = (proc.stdout or "") + (proc.stderr or "")
    for m in re.finditer(r"(\d+) (passed|failed|skipped|error)", tail):
        count, kind = int(m.group(1)), m.group(2)
        match kind:
            case "passed":
                res.passed = count
            case "failed":
                res.failed = count
            case "skipped":
                res.skipped = count
            case "error":
                res.failed += count
    res.status = "PASS" if proc.returncode == 0 else "FAIL"
    if res.status == "FAIL":
        failing = [line for line in tail.splitlines() if line.startswith("FAILED")]
        res.detail = failing[:5]
    return res


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("only", nargs="*", help="suite names to run (default: all)")
    args = ap.parse_args(argv)

    wanted = {k: v for k, v in SUITES.items() if not args.only or any(o in k for o in args.only)}
    if not wanted:
        print(f"no suite matches {args.only!r}", file=sys.stderr)
        return 2

    exe = _binary()
    print(f"oracle: {exe or '<none — binary-dependent suites will SKIP>'}")
    print(f"{'suite':<16} {'status':<7} {'pass':>5} {'fail':>5} {'skip':>5} {'s':>6}  gate")
    results: list[Result] = []
    for name, (path, gate, needs) in wanted.items():
        r = run_one(name, path, gate, needs)
        results.append(r)
        print(f"{r.name:<16} {r.status:<7} {r.passed:>5} {r.failed:>5} {r.skipped:>5} "
              f"{r.seconds:>6.1f}  {r.gate}")
        for line in r.detail:
            print(f"    {line}")
        if r.note:
            print(f"    note: {r.note}")

    ran = sum(1 for r in results if r.status in ("PASS", "FAIL"))
    skipped = sum(1 for r in results if r.status in ("SKIP", "MISSING"))
    failed = sum(1 for r in results if r.status == "FAIL")
    # A gate that disappeared is a finding, not a skip: the test file is the gate.
    missing = sum(1 for r in results if r.status == "MISSING")
    total_pass = sum(r.passed for r in results)
    total_fail = sum(r.failed for r in results)
    print(f"\n{ran} ran, {skipped} not run, {failed} failed"
          f" — {total_pass} passed / {total_fail} failed assertions")
    if skipped:
        print("not run: " + ", ".join(r.name for r in results if r.status in ("SKIP", "MISSING")))
    if missing:
        print("missing: " + ", ".join(r.name for r in results if r.status == "MISSING"))
    return 1 if (failed or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
