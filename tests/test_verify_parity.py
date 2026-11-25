"""``verify`` parity: the citation answer against live bytes.

Offline, the committed oracle table is replayed on a root with no index, so the
only field that differs is ``stale`` (``unknown``, as CLI.md documents); every
position and the exit code are compared exactly. The live half rebuilds the
indexed tree and compares the whole answer, ``stale`` included.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pyegr import cli

if TYPE_CHECKING:
    from tests.conftest import StubIndexCache

FIXTURES = Path(__file__).parent / "fixtures"
TREE = FIXTURES / "snippet_tree"


def rows() -> list[dict[str, Any]]:
    return json.loads((FIXTURES / "verify_cases.json").read_text())


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def prepare(tmp_path: Path) -> None:
    for name in ("alpha.txt", "crlf.txt"):
        (tmp_path / name).write_bytes((TREE / name).read_bytes())


# ---------------------------------------------------------------------------
# offline: every row that needs no index
# ---------------------------------------------------------------------------


def test_recorded_rows_without_an_index(tmp_path: Path) -> None:
    prepare(tmp_path)
    checked = 0
    for row in rows():
        if row["case"] == "unreadable":
            continue  # its recorded message names an absolute scratch path
        if row["case"] == "stale":
            continue  # the index-dependent verdict is the live test's job
        quoted = str(row["quote"])
        code, stdout, stderr = run_cli(
            ["--root", str(tmp_path), "verify", str(row["citation"]),
             "--quote", quoted, "--json"]
        )
        assert code == row["exit"], f"{row['case']}: {stderr}"
        expected = json.loads(str(row["stdout"]))
        if "found" in expected and expected["stale"] != "deleted":
            # absent from the index is the documented answer; `deleted` is a fact
            # about the file, not about the index, so it stands.
            expected["stale"] = "unknown"
        assert json.loads(stdout) == expected, row["case"]
        checked += 1
    assert checked >= 8


def test_past_eof_warns_on_stderr_without_touching_stdout(tmp_path: Path) -> None:
    prepare(tmp_path)
    code, stdout, stderr = run_cli(
        ["--root", str(tmp_path), "verify", "alpha.txt:999", "--quote", "needle", "--json"]
    )
    assert code == 0
    assert json.loads(stdout)["found"] is False
    assert "past EOF" in stderr


def test_crlf_is_a_fact_about_the_file(tmp_path: Path) -> None:
    prepare(tmp_path)
    code, stdout, _ = run_cli(
        ["--root", str(tmp_path), "verify", "crlf.txt:2", "--quote", "crlfneedle", "--json"]
    )
    assert code == 0
    doc = json.loads(stdout)
    assert doc["crlf"] is True
    assert doc["line"] == 2
    assert doc["byte_offset"] == (TREE / "crlf.txt").read_bytes().find(b"crlfneedle")


@pytest.mark.parametrize(
    "citation",
    [
        "alpha.txt",
        "alpha.txt:abc",
        "alpha.txt:-1",
        "alpha.txt:3x",
        "alpha.txt:99999999999999999999999999",
    ],
)
def test_non_path_line_is_a_usage_error(citation: str) -> None:
    code, stdout, _ = run_cli(["verify", citation, "--quote", "x", "--json"])
    assert code == 2
    assert "PATH:LINE" in json.loads(stdout)["error"]["message"]


def test_empty_quote_never_claims_a_hit(tmp_path: Path) -> None:
    prepare(tmp_path)
    code, stdout, _ = run_cli(
        ["--root", str(tmp_path), "verify", "alpha.txt:3", "--quote", "", "--json"]
    )
    assert code == 0
    doc = json.loads(stdout)
    assert doc["found"] is False
    assert doc["byte_offset"] is None


def test_unreadable_file_is_a_command_failure(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        raise pytest.skip.Exception("root can read a chmod-000 file")
    prepare(tmp_path)
    os.chmod(tmp_path / "alpha.txt", 0o000)
    try:
        code, stdout, _ = run_cli(
            ["--root", str(tmp_path), "verify", "alpha.txt:3", "--quote", "needle", "--json"]
        )
    finally:
        os.chmod(tmp_path / "alpha.txt", 0o644)
    assert code == 1
    message = json.loads(stdout)["error"]["message"]
    assert "the citation cannot be checked" in message


# ---------------------------------------------------------------------------
# live: the whole table, oracle vs pyegr
# ---------------------------------------------------------------------------


def test_live_table_matches_the_oracle(
    tmp_path: Path, stub_index: StubIndexCache
) -> None:
    binary = os.environ.get("EGR_BIN")
    if not binary:
        raise pytest.skip.Exception("set EGR_BIN to the oracle binary for the live half")
    source = tmp_path / "source"
    source.mkdir()
    prepare(source)
    # Oracle-built, from the session cache: every case below mutates mtimes or
    # permissions on the tree and re-reads, never re-indexes.
    root = stub_index.copy(source, tmp_path / "tree", builder="oracle")

    alpha = root / "alpha.txt"
    original_mtime = alpha.stat().st_mtime_ns
    checked = 0
    for row in rows():
        case = str(row["case"])
        if case == "stale":
            bumped = original_mtime + 100_000_000_000
            os.utime(alpha, ns=(bumped, bumped))
        if case == "unreadable":
            os.chmod(alpha, 0o000)
        argv = ["--root", str(root), "verify", str(row["citation"]),
                "--quote", str(row["quote"]), "--json"]
        oracle = subprocess.run(
            [binary, *argv], capture_output=True, text=True, timeout=60
        )
        mine = run_cli(argv)
        if case == "unreadable":
            os.chmod(alpha, 0o644)
        if case == "stale":
            os.utime(alpha, ns=(original_mtime, original_mtime))
        assert mine[0] == oracle.returncode, case
        if case == "unreadable":
            # The message names the absolute path, which differs from the
            # recorded run's scratch root; the shape must still match.
            assert json.loads(mine[1])["error"]["message"].endswith(
                "the citation cannot be checked: Permission denied (os error 13)"
            )
        else:
            assert mine[1] == oracle.stdout, case
        checked += 1
    assert checked == len(rows())
