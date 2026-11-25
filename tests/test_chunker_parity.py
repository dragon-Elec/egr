"""Chunker parity: the Rust binary is the oracle.

Two layers:
  * a committed golden file (tests/fixtures/chunker_golden.json) generated from
    the binary, so this runs with no egr installed;
  * a live parity test against EGR_BIN (default: `egr` on PATH) over
    probe/corpus when the binary is available.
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

from pyegr.chunker import chunk  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "chunker_golden.json"
EDGE = HERE / "fixtures" / "edge"
REPO = pathlib.Path(os.environ.get("EGR_REPO", "/media/ray/data/maintainance/basic-RE/egr"))


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _oracle_chunks(path: pathlib.Path, tmp: pathlib.Path) -> dict[str, list[dict]]:
    """Index `path` with the stub embedder and read chunk text back."""
    import sqlite3

    exe = _binary()
    if exe is None:  # caller guards this, but ty cannot see across the helper
        raise RuntimeError("no egr binary to act as oracle")
    root = tmp / "idx"
    root.mkdir()
    subprocess.run(
        [exe, "index", str(path), "--root", str(root), "--embedder", "stub", "--json"],
        check=True, capture_output=True, timeout=600,
    )
    db = sqlite3.connect(root / "egr" / "index.db")
    rows = db.execute(
        "select ch.path, ch.start_line, ch.end_line, f.c0 from chunks ch"
        " join chunks_fts_content f on f.id = ch.id order by ch.path, ch.start_line"
    ).fetchall()
    out: dict[str, list[dict]] = {}
    for p, s, e, t in rows:
        out.setdefault(str(p), []).append({"start_line": s, "end_line": e, "text": t})
    return out


def test_committed_golden_matches() -> None:
    golden = json.loads(GOLDEN.read_text())
    for name, rows in golden.items():
        text = (EDGE / name).read_text()
        mine = chunk(text)
        assert len(mine) == len(rows), f"{name}: count {len(mine)} != {len(rows)}"
        for got, want in zip(mine, rows):
            assert (got.start_line, got.end_line, got.text) == (
                want["start_line"], want["end_line"], want["text"]
            ), f"{name}: chunk at line {want['start_line']} differs"


def test_whitespace_only_is_empty() -> None:
    assert chunk("   \n\t\n\n") == []


def test_long_line_is_split_under_the_cap() -> None:
    for c in chunk("x" * 5000):
        assert len(c.text) <= 2000


def test_cjk_counts_chars_not_bytes() -> None:
    for c in chunk("漢" * 3000):
        assert len(c.text) <= 2000


def test_lines_are_one_based_and_inclusive(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "two.txt"
    p.write_text("alpha\nbeta\n")
    (c,) = chunk(p.read_text())
    # The trailing newline yields a third, empty piece, and line accounting
    # follows pieces, not content: end_line is 3 here and the Rust oracle agrees.
    assert (c.start_line, c.end_line) == (1, 3)
    assert c.text == "alpha\nbeta"


PROBE = REPO / "probe" / "corpus"


@pytest.mark.skipif(
    _binary() is None or not PROBE.is_dir(),
    reason="needs the egr binary and the probe corpus",
)
def test_parity_with_binary_on_probe_corpus(tmp_path: pathlib.Path) -> None:
    src = PROBE
    oracle = _oracle_chunks(src, tmp_path)
    checked = 0
    for path_str, rows in oracle.items():
        text = pathlib.Path(path_str).read_text()
        mine = chunk(text)
        assert len(mine) == len(rows), f"{path_str}: {len(mine)} != {len(rows)} chunks"
        for got, want in zip(mine, rows):
            checked += 1
            assert (got.start_line, got.end_line, got.text) == (
                want["start_line"], want["end_line"], want["text"]
            ), f"{path_str}: chunk at line {want['start_line']} differs"
    assert checked >= 40, f"expected the probe corpus's chunks, checked {checked}"
