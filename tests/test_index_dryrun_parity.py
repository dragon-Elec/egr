"""`index --dry-run` parity: the port's prediction must match the binary's.

Everything is compared except `timings_ms`, which is a clock reading and cannot
match; its key set is asserted instead. The key ORDER is compared, because the
oracle emits a fixed order and byte-diffing two runs is how a field gets noticed
missing.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

REPO = pathlib.Path(__file__).resolve().parents[1]
CORPUS = REPO / "probe" / "corpus"


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _run(argv: list[str]) -> dict:
    out = subprocess.run(
        argv, capture_output=True, text=True, timeout=600, cwd=REPO,
        env={k: v for k, v in os.environ.items() if not k.startswith("EGR_CHUNK")},
    )
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
@pytest.mark.parametrize(
    "extra",
    [[], ["--embedder", "stub"], ["--chunk-max-chars", "500"], ["--no-ignore"]],
    ids=["default", "stub", "cap500", "no-ignore"],
)
def test_dry_run_matches_the_oracle(extra: list[str]) -> None:
    # Subcommand-level flags go after the verb; both parsers accept that form.
    ours = _run(
        [sys.executable, "-m", "pyegr.cli", "index", "--dry-run", str(CORPUS), "--json", *extra]
    )
    exe = _binary()
    assert exe is not None  # the skipif above guarantees it
    theirs = _run([exe, "index", "--dry-run", str(CORPUS), "--json", *extra])

    assert list(ours) == list(theirs), f"key order differs: {list(ours)} vs {list(theirs)}"
    assert ours["timings_ms"].keys() == theirs["timings_ms"].keys()
    for key in ours:
        if key == "timings_ms":
            continue
        assert ours[key] == theirs[key], f"{key}: {ours[key]!r} != {theirs[key]!r}"


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
def test_force_with_dry_run_is_usage() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "pyegr.cli", "index", "--force", "--dry-run", str(CORPUS), "--json"],
        capture_output=True, text=True, timeout=120, cwd=REPO,
    )
    assert out.returncode == 2
    payload = json.loads(out.stdout)
    assert "error" in payload and payload["error"]["hint"]
