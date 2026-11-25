"""Freshness parity: the per-hit verdict against the index's recorded stamp.

Offline tests replay the committed oracle table (``freshness_cases.json``) on a
deterministic tree: mtime is pinned with ``os.utime`` so the whole-second
comparison is exercised, not raced. The live half re-indexes a scratch tree with
the stub embedder and reads the verdict out of ``egr search --json``.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from pyegr import freshness

FIXTURES = Path(__file__).parent / "fixtures"
PINNED_MTIME = 1_700_000_000
CONTENT = b"alpha beta gamma\nthe needle is here\n"


def cases() -> list[dict[str, Any]]:
    return json.loads((FIXTURES / "freshness_cases.json").read_text())


def pin(path: Path, seconds: int = PINNED_MTIME) -> None:
    os.utime(path, (seconds, seconds))


def build(tmp_path: Path) -> tuple[Path, int, int]:
    """The file an index run would have stamped: pinned mtime, known size."""
    target = tmp_path / "a.txt"
    target.write_bytes(CONTENT)
    pin(target)
    return target, PINNED_MTIME, len(CONTENT)


# ---------------------------------------------------------------------------
# the oracle case table, replayed deterministically
# ---------------------------------------------------------------------------


def test_golden_case_table_matches_the_oracle(tmp_path: Path) -> None:
    for case in cases():
        name = str(case["case"])
        target, mtime, size = build(tmp_path)
        assert freshness.freshness_for(str(target), mtime, size).stale == "fresh"
        match name:
            case "untouched":
                pass
            case "touched_mtime":
                pin(target, PINNED_MTIME + 1)
            case "resized":
                with target.open("ab") as fh:
                    fh.write(b"grown\n")
            case "truncated":
                target.write_bytes(CONTENT[: len(CONTENT) // 2])
            case "deleted":
                target.unlink()
            case "unreadable_file_mode":
                if os.geteuid() == 0:
                    raise pytest.skip.Exception("root can stat a chmod-000 file")
                os.chmod(target, 0o000)
            case "unreadable_parent_dir":
                if os.geteuid() == 0:
                    raise pytest.skip.Exception("root can stat inside a chmod-000 directory")
                child = tmp_path / "sub" / "a.txt"
                child.parent.mkdir()
                child.write_bytes(CONTENT)
                pin(child)
                os.chmod(child.parent, 0o000)
                target, mtime, size = child, PINNED_MTIME, len(CONTENT)
            case "content_changed_mtime_kept":
                target.write_bytes(bytes(b if b != ord("a") else ord("x") for b in CONTENT))
                pin(target)
            case _:
                raise AssertionError(f"unknown fixture case {name!r}")
        try:
            got = freshness.freshness_for(str(target), mtime, size)
        finally:
            for directory in (tmp_path, tmp_path / "sub"):
                if directory.exists():
                    os.chmod(directory, 0o755)
            if target.exists():
                os.chmod(target, 0o644)
        assert got.stale == case["oracle_stale"], f"{name}: {got.stale}"
        assert got.indexed_mtime == mtime, "indexed_mtime is the DB value, always"


def test_the_table_covers_every_state() -> None:
    recorded = {str(case["oracle_stale"]) for case in cases()}
    assert recorded == set(freshness.STALE_STATES)
    assert any("content_changed" in str(case["case"]) for case in cases())


# ---------------------------------------------------------------------------
# the rules, one at a time
# ---------------------------------------------------------------------------


def test_untouched_file_is_fresh_and_reports_the_db_mtime(tmp_path: Path) -> None:
    target, mtime, size = build(tmp_path)
    got = freshness.freshness_for(str(target), mtime, size)
    assert got.stale == freshness.FRESH
    assert got.indexed_mtime == mtime


def test_size_change_is_changed(tmp_path: Path) -> None:
    target, mtime, size = build(tmp_path)
    target.write_bytes(CONTENT + b"more\n")
    assert freshness.freshness_for(str(target), mtime, size).stale == freshness.CHANGED


def test_mtime_change_at_identical_size_is_changed(tmp_path: Path) -> None:
    target, mtime, size = build(tmp_path)
    pin(target, mtime - 1)
    assert freshness.freshness_for(str(target), mtime, size).stale == freshness.CHANGED


def test_missing_file_is_deleted_and_still_reports_indexed_mtime(tmp_path: Path) -> None:
    got = freshness.freshness_for(str(tmp_path / "gone.txt"), 1_700_000_000, 42)
    assert got.stale == freshness.DELETED
    assert got.indexed_mtime == 1_700_000_000


def test_a_parent_that_became_a_file_is_deleted(tmp_path: Path) -> None:
    parent = tmp_path / "d"
    parent.write_text("now a file")
    got = freshness.freshness_for(str(parent / "x.txt"), 1, 1)
    assert got.stale == freshness.DELETED, "NotADirectory is definitive absence"


@pytest.mark.skipif(os.geteuid() == 0, reason="root resolves a symlink loop")
def test_unstattable_path_is_unknown_and_says_why(tmp_path: Path) -> None:
    a, b = tmp_path / "loop_a", tmp_path / "loop_b"
    a.symlink_to(b)
    b.symlink_to(a)
    err = io.StringIO()
    got = freshness.freshness_for(str(a), 1, 1, err=err)
    assert got.stale == freshness.UNKNOWN
    assert "stat failed" in err.getvalue()
    assert "stale=unknown" in err.getvalue()


def test_same_size_and_second_reads_fresh_even_if_content_changed(tmp_path: Path) -> None:
    target, mtime, size = build(tmp_path)
    target.write_bytes(b"XXXXX" + CONTENT[5:])
    pin(target)
    assert freshness.freshness_for(str(target), mtime, size).stale == freshness.FRESH, (
        "a stat cannot see bytes; claiming otherwise would mean reading every hit"
    )


def test_cache_answers_once_per_path(tmp_path: Path) -> None:
    target, mtime, size = build(tmp_path)
    cache = freshness.StatCache()
    first = cache.check(str(target), mtime, size)
    target.unlink()
    second = cache.check(str(target), mtime, size)
    assert first.stale == freshness.FRESH
    assert second == first, "one stat per path per run is the definition"


def test_pre_epoch_mtime_compares_as_zero_with_a_warning(tmp_path: Path) -> None:
    target = tmp_path / "old.txt"
    target.write_bytes(b"x\n")
    os.utime(target, (-1_000_000_000, -1_000_000_000))
    err = io.StringIO()
    got = freshness.freshness_for(str(target), 0, 2, err=err)
    assert got.stale == freshness.FRESH, "index stores 0 for a pre-epoch stamp"
    assert "before the unix epoch" in err.getvalue()


def test_empty_file_stats_cleanly(tmp_path: Path) -> None:
    target = tmp_path / "empty.txt"
    target.write_bytes(b"")
    pin(target)
    assert freshness.freshness_for(str(target), PINNED_MTIME, 0).stale == freshness.FRESH


# ---------------------------------------------------------------------------
# live parity against the oracle
# ---------------------------------------------------------------------------


def egr_bin() -> str:
    binary = os.environ.get("EGR_BIN")
    if not binary:
        raise pytest.skip.Exception("set EGR_BIN to the oracle binary for the live half")
    return binary


def run_json(argv: list[str], cwd: Path) -> dict[str, Any]:
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, f"{argv}: {done.stdout}\n{done.stderr}"
    return json.loads(done.stdout)

def test_live_search_verdicts_match_the_oracle(tmp_path: Path) -> None:
    binary = egr_bin()
    (tmp_path / "a.txt").write_bytes(CONTENT)
    (tmp_path / "b.txt").write_bytes(b"other text with needle\n")
    run_json([binary, "index", "--embedder", "stub", "--json", "."], tmp_path)

    def verdicts() -> dict[str, str]:
        doc: dict[str, Any] = run_json(
            [binary, "search", "needle", "--embedder", "stub", "--detail", "paths",
             "--vector-weight", "1", "--lexical-weight", "0", "--k", "50", "--json"],
            tmp_path,
        )
        return {Path(hit["path"]).name: hit["stale"] for hit in doc["results"]}

    assert verdicts() == {"a.txt": "fresh", "b.txt": "fresh"}

    pin(tmp_path / "a.txt", int((tmp_path / "a.txt").stat().st_mtime) + 10)
    (tmp_path / "b.txt").unlink()
    live = verdicts()
    assert live["a.txt"] == "changed"
    # The index still holds the chunk; the hit is disclosed as deleted rather
    # than dropped, which is the whole point of a freshness stamp.
    assert live["b.txt"] == "deleted"

    # The deleted file's verdict comes from `status --check`, the same module.
    status = run_json([binary, "--root", str(tmp_path), "status", "--check", "--json"], tmp_path)
    deleted = {Path(e["path"]).name: e["status"] for e in status["stale"]["paths"]}
    assert deleted["b.txt"] == "deleted"

    db = tmp_path / "egr" / "index.db"
    conn = sqlite3.connect(db)
    try:
        stored = dict(
            (Path(path).name, (int(mtime), int(size)))
            for path, mtime, size in conn.execute("SELECT path, mtime, size FROM files")
        )
    finally:
        conn.close()
    mtime, size = stored["a.txt"]
    assert freshness.freshness_for(str(tmp_path / "a.txt"), mtime, size).stale == "changed"
    b_mtime, b_size = stored["b.txt"]
    assert (
        freshness.freshness_for(str(tmp_path / "b.txt"), b_mtime, b_size).stale
        == "deleted"
    )
