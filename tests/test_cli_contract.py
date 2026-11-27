"""The CLI contract, checked against recorded oracle output.

Two layers:

* Every usage case is replayed from ``tests/fixtures/oracle_usage.json`` — the
  oracle's argv, exit code, stdout and stderr recorded on this machine. The
  Python CLI must match the exit code and the envelope shape; the message and
  hint must match too *except* where the text is argparse-shaped (clap's own
  missing-argument/unknown-flag prose), which is recorded in ``CLAP_SHAPED``
  and compared structurally.
* Success envelopes that need no model are produced here for real
  (``status``, ``status --check``, ``verify``); the envelopes that need an
  index or a pipeline are validated as recorded key sets, which is the honest
  check until the store/search/quick lanes land. When ``$EGR_BIN`` points at
  the oracle, the live-comparison tests re-run it and compare directly.

Run the live half with::

    EGR_BIN=/media/ray/data/maintainance/basic-RE/egr/target/release/egr \\
        pytest tests/test_cli_contract.py
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from pyegr import cli, render
from pyegr.errors import EgrError

FIXTURES = Path(__file__).parent / "fixtures"
ORACLE_USAGE: dict[str, Any] = json.loads((FIXTURES / "oracle_usage.json").read_text())
EGR_BIN = os.environ.get("EGR_BIN")

#: Cases whose oracle text comes from clap's own renderer. The wording is
#: argparse's on this side, so only the exit class and envelope shape are
#: compared; see the report's "where wording differs" section.
CLAP_SHAPED = {
    "no_query",
    "search_missing_query",
    "index_missing_path",
    "unknown_flag",
    "unknown_verb",
    "verify_missing_quote",
}


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def one_envelope(code: int, stdout: str) -> dict[str, Any]:
    assert code in (1, 2), f"failure case exited {code}"
    assert stdout.count("\n") == 1, f"expected exactly one line, got {stdout!r}"
    obj = json.loads(stdout)
    assert set(obj) == {"error"}, obj
    inner = obj["error"]
    assert set(inner) == {"message", "hint"}, inner
    assert isinstance(inner["message"], str) and inner["message"]
    assert isinstance(inner["hint"], str) and inner["hint"]
    return obj


# ---------------------------------------------------------------------------
# usage failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ORACLE_USAGE))
def test_usage_case_matches_oracle_exit_and_envelope(name: str) -> None:
    record = ORACLE_USAGE[name]
    code, stdout, stderr = run_cli(record["argv"])
    assert code == record["exit"], f"{name}: {stdout or stderr}"
    obj = one_envelope(code, stdout)

    if name not in CLAP_SHAPED:
        expected = json.loads(record["stdout"])["error"]
        assert obj["error"] == expected, name


def test_human_mode_failure_goes_to_stderr_with_empty_stdout() -> None:
    code, stdout, stderr = run_cli(["search", ""])
    assert code == 1
    assert stdout == ""
    assert stderr.startswith("Error: empty query — provide search terms")


def test_unknown_flag_without_json_is_usage_on_stderr() -> None:
    code, stdout, stderr = run_cli(["quick", "q", ".", "--bogus"])
    assert code == 2
    assert stdout == ""
    assert "unrecognized arguments" in stderr or "bogus" in stderr


def test_json_is_detected_before_parsing() -> None:
    # A rejected flag *name* must still come back as one object on stdout:
    # the oracle scans raw argv for --json before clap runs.
    code, stdout, _ = run_cli(["--json", "quick", "q", ".", "--nope"])
    assert code == 2
    one_envelope(code, stdout)


def test_no_arguments_is_a_usage_error() -> None:
    code, stdout, _ = run_cli(["--json"])
    assert code == 2
    obj = one_envelope(code, stdout)
    assert obj["error"]["message"] == "a subcommand is required"


def test_no_arguments_without_json_is_usage_on_stderr() -> None:
    code, stdout, stderr = run_cli([])
    assert code == 2
    assert stdout == ""
    assert "subcommand" in stderr


def test_empty_query_is_a_command_failure_not_a_usage_error() -> None:
    # CLI.md constraint 9: a search for nothing must not return confident
    # nonsense. It is exit 1 (the query was well formed) with its own hint.
    code, stdout, _ = run_cli(["search", "   ", "--json"])
    assert code == 1
    obj = one_envelope(code, stdout)
    assert obj["error"] == {
        "message": "empty query — provide search terms",
        "hint": "pass real search terms",
    }


def test_drop_ambiguity_is_a_command_failure() -> None:
    for argv, message in (
        (["drop", "--json"], "specify a path or --all"),
        (["drop", "x", "--all", "--json"], "drop takes either a path or --all, not both"),
    ):
        code, stdout, _ = run_cli(argv)
        assert code == 1, argv
        obj = one_envelope(code, stdout)
        assert obj["error"]["message"] == message
        assert obj["error"]["hint"] == "run with --help for usage"


def test_verify_citation_shape_is_a_usage_error() -> None:
    code, stdout, _ = run_cli(["verify", "src/main.rs", "--quote", "x", "--json"])
    assert code == 2
    obj = one_envelope(code, stdout)
    assert obj["error"]["message"] == (
        "verify needs a PATH:LINE citation (got 'src/main.rs') — e.g. src/main.rs:42"
    )


# ---------------------------------------------------------------------------
# status: the unindexed and indexed envelopes
# ---------------------------------------------------------------------------


def test_status_unindexed_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_SOCKET", str(tmp_path / "absent.sock"))
    code, stdout, _ = run_cli(["--root", str(tmp_path), "status", "--json"])
    assert code == 0
    doc = json.loads(stdout)
    assert list(doc) == ["root", "indexed", "daemon"]
    assert doc["root"] == str(tmp_path)
    assert doc["indexed"] is False
    assert list(doc["daemon"]) == ["running", "pid", "uptime_s", "rss_mb", "socket"]
    assert doc["daemon"]["running"] is False
    assert doc["daemon"]["socket"] == str(tmp_path / "absent.sock")


def _make_index(root: Path, *, files: list[tuple[str, int, int]]) -> None:
    """Write the smallest DB + EGR2 header that status reads.

    The schema mirrors ``Store::init``; the vector file carries a full
    header + scales + rowids + rows so a stricter reader cannot call it
    truncated. Only the header is consulted for the verdict.
    """
    egr = root / "egr"
    egr.mkdir()
    db = egr / "index.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(
            """
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE chunks(
                id INTEGER PRIMARY KEY, path TEXT NOT NULL,
                start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
                mtime INTEGER NOT NULL, size INTEGER NOT NULL, hash TEXT NOT NULL);
            CREATE INDEX idx_chunks_path ON chunks(path);
            CREATE TABLE files(
                path TEXT PRIMARY KEY, size INTEGER NOT NULL,
                mtime INTEGER NOT NULL, hash TEXT NOT NULL, ceremony TEXT);
            CREATE TABLE chunk_vectors(
                key TEXT PRIMARY KEY, model_id TEXT NOT NULL,
                dim INTEGER NOT NULL, vec BLOB NOT NULL);
            """
        )
        conn.execute("INSERT INTO meta VALUES ('model', 'stub-256'), ('dim', '8')")
        for i, (path, count) in enumerate(
            [(p, 1) for p, _, _ in files], start=1
        ):
            conn.execute(
                "INSERT INTO chunks(id,path,start_line,end_line,mtime,size,hash) "
                "VALUES (?,?,1,2,?,?,?)",
                (i, path, files[i - 1][1], files[i - 1][2], "h"),
            )
        for path, mtime, size in files:
            conn.execute(
                "INSERT INTO files(path,size,mtime,hash,ceremony) VALUES (?,?,?,?,'c')",
                (path, size, mtime, "h"),
            )
    dim = 8
    count = len(files)
    vectors = bytearray()
    vectors += b"EGR2" + struct.pack("<II", dim, count) + bytes(16)
    vectors += b"\x00\x00\x80\x3f" * dim  # scales
    vectors += b"".join(struct.pack("<q", i + 1) for i in range(count))
    vectors += bytes(count * dim)
    (egr / "vectors.bin").write_bytes(bytes(vectors))


def test_status_indexed_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_SOCKET", str(tmp_path / "absent.sock"))
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("alpha\nbeta\n")
    b.write_text("gamma\n")
    _make_index(root=tmp_path, files=[(str(a), int(a.stat().st_mtime), a.stat().st_size),
                                      (str(b), int(b.stat().st_mtime), b.stat().st_size)])

    code, stdout, _ = run_cli(["--root", str(tmp_path), "status", "--json"])
    assert code == 0
    doc = json.loads(stdout)
    assert list(doc) == [
        "root", "indexed", "model", "dim", "runtime", "runtime_recorded",
        "chunks", "paths", "vectors", "vectors_mismatch", "daemon",
    ]
    assert doc["indexed"] is True
    assert doc["model"] == "stub-256"
    assert doc["dim"] == 8
    # `_make_index` writes no runtime row: a pre-marker index is reported as ort
    # WITH the flag, so a consumer can tell an assertion from an assumption.
    assert doc["runtime"] == "ort"
    assert doc["runtime_recorded"] is False
    assert doc["chunks"] == 2
    assert doc["paths"] == 2
    assert doc["vectors"] == "consistent"
    assert doc["vectors_mismatch"] is None

    if EGR_BIN:
        live = subprocess.run(
            [EGR_BIN, "--root", str(tmp_path), "status", "--json"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert json.loads(live.stdout) == doc

    code, stdout, _ = run_cli(["--root", str(tmp_path), "status", "--check", "--json"])
    assert code == 0
    checked = json.loads(stdout)
    assert checked["stale"] == {
        "files": 2, "fresh": 2, "changed": 0, "deleted": 0, "unknown": 0, "paths": []
    }


def test_status_fleet_zero_daemons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_TEST_FLEET_DIRS", str(tmp_path))
    code, stdout, _ = run_cli(["status", "--fleet", "--json"])
    assert code == 0
    assert json.loads(stdout) == {"fleet": []}


def test_status_fleet_reports_a_node_that_does_not_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = tmp_path / "dead.sock"
    dead.write_text("")
    monkeypatch.setenv("EGR_TEST_FLEET_DIRS", str(tmp_path))
    code, stdout, _ = run_cli(["status", "--fleet", "--json"])
    assert code == 0
    assert json.loads(stdout) == {"fleet": [None]}
    if EGR_BIN:
        oracle = EGR_BIN
        assert oracle is not None
        live = subprocess.run(
            [oracle, "status", "--fleet", "--json"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert json.loads(live.stdout) == {"fleet": [None]}


def test_status_check_reports_changed_and_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EGR_SOCKET", str(tmp_path / "absent.sock"))
    live = tmp_path / "live.txt"
    gone = tmp_path / "gone.txt"
    live.write_text("one\n")
    gone.write_text("two\n")
    _make_index(
        root=tmp_path,
        files=[
            (str(live), int(live.stat().st_mtime) - 5, live.stat().st_size),
            (str(gone), int(gone.stat().st_mtime), gone.stat().st_size),
        ],
    )
    gone.unlink()
    code, stdout, _ = run_cli(["--root", str(tmp_path), "status", "--check", "--json"])
    assert code == 0
    stale = json.loads(stdout)["stale"]
    assert stale["changed"] == 1
    assert stale["deleted"] == 1
    assert {row["status"] for row in stale["paths"]} == {"changed", "deleted"}


# ---------------------------------------------------------------------------
# verify: found / deleted / past EOF, all exit 0
# ---------------------------------------------------------------------------


def test_verify_found(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"alpha\nbeta\nthe needle is here\n")
    code, stdout, _ = run_cli(
        ["--root", str(tmp_path), "verify", f"{target}:3",
         "--quote", "the needle is here", "--json"]
    )
    assert code == 0
    assert json.loads(stdout) == {
        "found": True,
        "byte_offset": 11,
        "line": 3,
        "crlf": False,
        "stale": "unknown",
    }


def test_verify_deleted_file_is_an_answer_not_a_failure(tmp_path: Path) -> None:
    code, stdout, _ = run_cli(
        ["--root", str(tmp_path), "verify", f"{tmp_path}/gone.txt:1",
         "--quote", "x", "--json"]
    )
    assert code == 0
    assert json.loads(stdout) == json.loads((FIXTURES / "verify_deleted.json").read_text())


def test_verify_line_past_eof_is_not_found(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"only line\n")
    code, stdout, stderr = run_cli(
        ["--root", str(tmp_path), "verify", f"{target}:99",
         "--quote", "only line", "--json"]
    )
    assert code == 0
    doc = json.loads(stdout)
    assert doc == {"found": False, "byte_offset": None, "line": None,
                   "crlf": False, "stale": "unknown"}
    assert "past EOF" in stderr


# ---------------------------------------------------------------------------
# success envelopes from replay: key sets, not executed pipelines
# ---------------------------------------------------------------------------


def test_index_dry_run_envelope_key_set() -> None:
    doc = json.loads((FIXTURES / "index_dry.json").read_text())
    assert list(doc) == [
        "dry_run", "wrote", "root", "target", "model", "files_seen",
        "files_would_update", "files_unchanged", "chunks", "bytes",
        "cached_vectors", "est_seconds", "skipped", "timings_ms",
    ]
    assert doc["dry_run"] is True and doc["wrote"] is False
    assert list(doc["skipped"]) == ["binary", "too_big", "non_utf8", "failed"]
    assert list(doc["timings_ms"]) == ["walk", "total"]


def test_quick_envelope_key_sets() -> None:
    doc = json.loads((FIXTURES / "quick_paths.json").read_text())
    assert list(doc) == [
        "query", "k", "mode", "locator", "judge", "est_seconds", "files",
        "suppressed_same_file", "skipped", "results", "timings_ms",
    ]
    assert list(doc["results"][0]) == [
        "rank", "path", "line", "line_end", "legs", "cosine", "cosine_source",
        "bm25", "bm25_state", "rrf",
    ]
    assert list(doc["results"][0]["legs"]) == ["vector", "lexical", "lexical_state"]
    snippet = json.loads((FIXTURES / "quick_snippet.json").read_text())
    assert list(snippet["results"][0]["match"]) == [
        "line", "text", "synthetic", "locator", "quote", "quote_truncated",
    ]
    full = json.loads((FIXTURES / "quick_full.json").read_text())
    assert "body" in full["results"][0]
    assert list(full["timings_ms"]) == [
        "walk", "static", "fts", "rerank", "judge_load", "embedder_load",
        "session_load", "tokenizer_load", "daemon", "judge", "via_daemon",
        "locator", "judge_pairs", "total",
    ]


def test_search_envelope_key_sets() -> None:
    doc = json.loads((FIXTURES / "search_paths.json").read_text())
    assert list(doc) == [
        "query", "k", "files", "suppressed_same_file", "results", "timings_ms",
    ]
    assert list(doc["results"][0]) == [
        "rank", "path", "line", "line_end", "stale", "indexed_mtime", "legs",
        "cosine", "bm25", "rrf",
    ]
    assert list(doc["timings_ms"]) == [
        "embedder_load", "session_load", "tokenizer_load", "store_open",
        "query_embed", "vector_scan", "lexical", "resolve", "daemon",
        "fallback_pages", "via_daemon", "total",
    ]


def test_status_fixture_key_sets() -> None:
    doc = json.loads((FIXTURES / "status_indexed.json").read_text())
    assert list(doc) == [
        "root", "indexed", "model", "dim", "chunks", "paths", "vectors",
        "vectors_mismatch", "daemon",
    ]
    checked = json.loads((FIXTURES / "status_check.json").read_text())
    assert list(checked["stale"]) == [
        "files", "fresh", "changed", "deleted", "unknown", "paths",
    ]


# ---------------------------------------------------------------------------
# live oracle: only when explicitly pointed at
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not EGR_BIN, reason="set EGR_BIN to the oracle binary")
def test_live_oracle_usage_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    oracle = EGR_BIN
    assert oracle is not None
    for name, record in ORACLE_USAGE.items():
        live = subprocess.run(
            [oracle, *record["argv"]],
            text=True,
            capture_output=True,
            check=False,
        )
        ours_code, ours_stdout, _ = run_cli(record["argv"])
        assert ours_code == live.returncode == record["exit"], name
        expected = json.loads(live.stdout)["error"]
        got = json.loads(ours_stdout)["error"]
        assert set(got) == set(expected)
        if name not in CLAP_SHAPED:
            assert got == expected, name


def test_corrupt_index_is_one_envelope_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EGR_SOCKET", str(tmp_path / "absent.sock"))
    egr = tmp_path / "egr"
    egr.mkdir()
    # A DB with no `meta` table is unreadable: whatever layer raises, main()
    # must turn it into one JSON object with the command-failure exit code.
    sqlite3.connect(egr / "index.db").close()
    code, stdout, _ = run_cli(["--root", str(tmp_path), "status", "--json"])
    assert code == 1
    one_envelope(code, stdout)


def test_errors_have_typed_families() -> None:
    assert issubclass(render.RenderError, EgrError)
    assert cli.EmptyQueryError.exit_code == 1
    assert cli.UsageError.exit_code == 2


def test_no_daemon_is_honoured_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`--no-daemon` stopped being a blanket usage error.

    It was one while the port had no in-process model and no child to spawn
    (`ba45577`). `quick` now runs the static table here and the judge in an
    `egr-gpu --oneshot` child (`tests/test_oneshot.py` gates that), so neither
    verb rejects the flag: each proceeds to its own real refusal. Being
    accepted and ignored was the `--embedder` defect; refusing outright is now
    the wrong answer too.
    """
    (tmp_path / "a.txt").write_text("needle\n", encoding="utf-8")
    code, stdout, _ = run_cli(
        ["search", "needle", "--no-daemon", "--json", "--root", str(tmp_path)]
    )
    assert code == 1
    assert "not indexed" in json.loads(stdout)["error"]["message"]

    # `quick`'s remaining refusal for this shape is the child binary, named.
    monkeypatch.setenv("EGR_GPU_BIN", str(tmp_path / "missing-egr-gpu"))
    code, stdout, _ = run_cli(
        ["quick", "needle", str(tmp_path), "--no-daemon", "--json"]
    )
    assert code == 1
    assert "EGR_GPU_BIN" in json.loads(stdout)["error"]["message"]
