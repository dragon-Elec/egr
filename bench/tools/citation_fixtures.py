"""Record the citation-layer parity fixtures from the oracle binary.

The three fixtures under ``tests/fixtures`` are oracle evidence, not hand-written
expectations, so they need a producer anyone can re-run:

    EGR_BIN=/path/to/egr python3 bench/tools/citation_fixtures.py --write
    python3 bench/tools/citation_fixtures.py --check   # compare, write nothing

Trees and scratch state live under ``/tmp/opencode/egr-fixtures`` and are fixed
path-for-path, so a rerun reproduces the same bytes (the index's own mtime
seconds are deliberately NOT recorded — they move on every run, and a fixture
that changes when nothing changed teaches nothing).

What is captured:

* ``snippet_search.json`` / ``snippet_quick.json`` — two oracle runs per query
  (``--detail snippet`` for the match, ``--detail full`` for the body it was
  derived from), joined by chunk, with paths made relative to a copied tree.
* ``freshness_cases.json`` — one mutation per case on one indexed tree, verdicts
  read from ``egr search --json`` (``status --check`` for the deleted file).
* ``verify_cases.json`` — exit code and stdout for every citation shape.

Indexing is the stub embedder: no model, no daemon load, ~10 ms per tree. That is
the only reason this script is allowed to run ``egr index`` at all.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
SCRATCH = Path("/tmp/opencode/egr-fixtures")
ORACLE = os.environ.get(
    "EGR_BIN", "/media/ray/data/maintainance/basic-RE/egr/target/release/egr"
)

FILES: dict[str, str] = {
    "alpha.txt": (
        "alpha beta gamma\n"
        "second line\n"
        "the needle is here\n"
        "tail line\n"
        "prefix " + "x" * 300 + " needle suffix\n"
        "café au lait needle lower\n"
    ),
    "sub/beta.txt": (
        "def getUserById(user_id):\n"
        "    \"\"\"Fetch a user.\"\"\"\n"
        "    return db.query('SELECT * FROM users WHERE id = ?', user_id)\n"
        "\n"
        "class HttpApiClient:\n"
        "    def __init__(self):\n"
        "        self.needle = 'needle value'\n"
    ),
    "notes/log.txt": (
        "2026-11-25T10:00:00 kernel: usb 1-1: new device\n"
        "\n"
        "\n"
        "2026-11-25T10:00:02 kernel: usb 1-1: USB disconnect\n"
        "2026-11-25T10:00:03 kernel: needle epilogue\n"
    ),
    "unicode.txt": "开头一行\nneedle " + "世" * 400 + "\n结尾 needle 行\n",
    "crlf.txt": "crlf first\r\nweird crlfneedle here\r\ncrlf third\r\n",
    "preview.txt": (
        "plain semantic content without the target word\n"
        "another line of prose about databases and indexes\n"
    ),
    "empty.txt": "",
}

SEARCH_QUERIES = [
    "needle", "getUserById", "USB disconnect", "café", "world",
    "crlfneedle", "line", "NEEDLE", "plain",
]
QUICK_QUERIES = [
    "needle", "getUserById", "usb disconnect", "database indexes",
    "kernel usb", "alpha beta line",
]
VERIFY_CASES = [
    ("good", "alpha.txt:3", "the needle is here"),
    ("stale", "alpha.txt:3", "the needle is here"),
    ("deleted", "gone.txt:1", "x"),
    ("past_eof", "alpha.txt:999", "needle"),
    ("not_found", "alpha.txt:3", "no such words"),
    ("crlf", "crlf.txt:2", "crlfneedle"),
    ("unreadable", "alpha.txt:3", "needle"),
    ("malformed_path", "alpha.txt", "x"),
    ("malformed_line", "alpha.txt:abc", "x"),
    ("malformed_negative", "alpha.txt:-1", "x"),
    ("malformed_huge", "alpha.txt:99999999999999999999999999", "x"),
]


def run(argv: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=300)


def build(name: str) -> Path:
    tree = SCRATCH / name / "tree"
    if tree.exists():
        shutil.rmtree(tree)
    for rel, body in FILES.items():
        path = tree / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body.encode())
    return tree


def index(tree: Path) -> None:
    done = run([ORACLE, "index", "--embedder", "stub", "--json", "."], tree)
    if done.returncode != 0:
        sys.exit(f"index {tree}: {done.stdout}\n{done.stderr}")


# ---------------------------------------------------------------------------
# snippets
# ---------------------------------------------------------------------------


def capture_snippets(tree: Path, family: str, queries: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"family": family, "tree": "snippet_tree", "queries": []}
    for query in queries:
        if family == "search":
            base = [ORACLE, "search", query, "--embedder", "stub", "--k", "10"]
        else:
            base = [ORACLE, "quick", "--fast", query, str(tree), "--k", "10"]
        snippet = run([*base, "--detail", "snippet", "--json"], tree)
        full = run([*base, "--detail", "full", "--json"], tree)
        if snippet.returncode != 0 or full.returncode != 0:
            sys.exit(f"{family} {query!r}: {snippet.stderr}\n{full.stderr}")
        snippet_doc = json.loads(snippet.stdout)
        full_doc = json.loads(full.stdout)
        bodies = {(hit["path"], hit["line"]): hit["body"] for hit in full_doc["results"]}
        results = []
        for hit in snippet_doc["results"]:
            results.append(
                {
                    "path": str(Path(hit["path"]).relative_to(tree)),
                    "line": hit["line"],
                    "line_end": hit["line_end"],
                    "leg_lexical": hit["legs"]["lexical"] is not None,
                    "body": bodies[(hit["path"], hit["line"])],
                    "match": hit["match"],
                }
            )
        out["queries"].append({"query": query, "results": results})
    return out


def stage_tree(tree: Path) -> None:
    dest = FIXTURES / "snippet_tree"
    if dest.exists():
        shutil.rmtree(dest)
    for rel in FILES:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((tree / rel).read_bytes())


# ---------------------------------------------------------------------------
# freshness
# ---------------------------------------------------------------------------

FRESHNESS_NOTES = {
    "untouched": "no change: live mtime second and size equal the indexed values",
    "touched_mtime": "mtime moved one second, size unchanged",
    "resized": "bytes appended, so size differs",
    "truncated": "content cut in half, so size differs",
    "deleted": "unlinked: ENOENT is definitive absence",
    "unreadable_file_mode": "chmod 000 does not deny stat, so the two facts still match; only a read fails",
    "unreadable_parent_dir": "chmod 000 on the parent makes stat fail with EACCES: neither absent nor matched",
    "content_changed_mtime_kept": "same length, different bytes, mtime restored: a stat cannot see content",
}


def search_verdicts(tree: Path) -> dict[str, str]:
    done = run(
        [ORACLE, "search", "needle", "--embedder", "stub", "--detail", "paths",
         "--vector-weight", "1", "--lexical-weight", "0", "--k", "50", "--json"],
        tree,
    )
    if done.returncode != 0:
        sys.exit(f"search: {done.stdout}\n{done.stderr}")
    return {hit["path"]: hit["stale"] for hit in json.loads(done.stdout)["results"]}


def stored(tree: Path, path: Path) -> tuple[int, int]:
    db = sqlite3.connect(tree / "egr" / "index.db")
    try:
        row = db.execute(
            "SELECT mtime, size FROM files WHERE path=?", (str(path),)
        ).fetchone()
    finally:
        db.close()
    if row is None:
        sys.exit(f"{path} is not in the files table")
    return int(row[0]), int(row[1])


def capture_freshness() -> list[dict[str, Any]]:
    tree = build("fresh")
    index(tree)
    alpha = tree / "alpha.txt"
    notes_dir = tree / "notes"
    crlf = tree / "crlf.txt"
    original = alpha.read_bytes()
    original_mtime = alpha.stat().st_mtime_ns
    original_crlf = crlf.read_bytes()
    crlf_mtime = crlf.stat().st_mtime_ns
    rows: list[dict[str, Any]] = []

    def restore() -> None:
        os.chmod(alpha, 0o644)
        os.chmod(notes_dir, 0o755)
        alpha.write_bytes(original)
        os.utime(alpha, ns=(original_mtime, original_mtime))
        crlf.write_bytes(original_crlf)
        os.utime(crlf, ns=(crlf_mtime, crlf_mtime))

    def record(case: str, path: Path) -> None:
        verdicts = search_verdicts(tree)
        if str(path) not in verdicts:
            sys.exit(f"{case}: {path} did not come back from search")
        size = stored(tree, path)[1]
        rows.append(
            {
                "case": case,
                "file": path.name,
                "oracle_stale": verdicts[str(path)],
                "oracle_stored_size": size,
                "oracle_run_all_fresh": all(v == "fresh" for v in verdicts.values()),
                "note": FRESHNESS_NOTES[case],
            }
        )

    record("untouched", tree / "preview.txt")

    os.utime(alpha, ns=(original_mtime + 100_000_000_000,) * 2)
    record("touched_mtime", alpha)
    restore()

    with alpha.open("ab") as fh:
        fh.write(b"grown\n")
    record("resized", alpha)
    restore()

    alpha.write_bytes(original[: len(original) // 2])
    record("truncated", alpha)
    restore()

    crlf.rename(tree / "gone.bin")
    status = run([ORACLE, "--root", str(tree), "status", "--check", "--json"], tree)
    if status.returncode != 0:
        sys.exit(f"status --check: {status.stdout}\n{status.stderr}")
    stale = next(
        entry["status"]
        for entry in json.loads(status.stdout)["stale"]["paths"]
        if entry["path"] == str(crlf)
    )
    rows.append(
        {
            "case": "deleted",
            "file": "crlf.txt",
            "oracle_stale": stale,
            "oracle_stored_size": stored(tree, crlf)[1],
            "oracle_run_all_fresh": False,
            "note": FRESHNESS_NOTES["deleted"],
        }
    )
    (tree / "gone.bin").rename(crlf)
    os.utime(crlf, ns=(crlf_mtime, crlf_mtime))

    os.chmod(alpha, 0o000)
    record("unreadable_file_mode", alpha)
    os.chmod(alpha, 0o644)

    os.chmod(notes_dir, 0o000)
    record("unreadable_parent_dir", notes_dir / "log.txt")
    os.chmod(notes_dir, 0o755)

    alpha.write_bytes(bytes(b if b != ord("a") else ord("x") for b in original))
    os.utime(alpha, ns=(original_mtime, original_mtime))
    record("content_changed_mtime_kept", alpha)
    restore()
    return rows


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def capture_verify() -> list[dict[str, Any]]:
    tree = build("fresh")
    index(tree)
    alpha = tree / "alpha.txt"
    original_mtime = alpha.stat().st_mtime_ns
    rows: list[dict[str, Any]] = []
    for case, citation, quote in VERIFY_CASES:
        if case == "stale":
            os.utime(alpha, ns=(original_mtime + 100_000_000_000,) * 2)
        if case == "unreadable":
            os.chmod(alpha, 0o000)
        done = run(
            [ORACLE, "--root", str(tree), "verify", citation, "--quote", quote, "--json"],
            tree,
        )
        if case == "unreadable":
            os.chmod(alpha, 0o644)
        if case == "stale":
            os.utime(alpha, ns=(original_mtime, original_mtime))
        rows.append(
            {
                "case": case,
                "citation": citation,
                "quote": quote,
                "exit": done.returncode,
                "stdout": done.stdout,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# write / check
# ---------------------------------------------------------------------------


def render() -> dict[Path, str]:
    snippet_tree = build("snippet")
    index(snippet_tree)
    stage_tree(snippet_tree)
    out: dict[Path, str] = {}
    for family, queries in (("search", SEARCH_QUERIES), ("quick", QUICK_QUERIES)):
        doc = capture_snippets(snippet_tree, family, queries)
        out[FIXTURES / f"snippet_{family}.json"] = (
            json.dumps(doc, ensure_ascii=False, indent=1) + "\n"
        )
    out[FIXTURES / "freshness_cases.json"] = json.dumps(capture_freshness(), indent=1) + "\n"
    out[FIXTURES / "verify_cases.json"] = json.dumps(capture_verify(), indent=1) + "\n"
    return out


def main(argv: list[str]) -> int:
    write = "--write" in argv
    differing = 0
    for path, body in render().items():
        current = path.read_text() if path.exists() else None
        if current == body:
            print(f"same    {path.relative_to(REPO)}")
            continue
        differing += 1
        print(f"CHANGED {path.relative_to(REPO)}")
        if write:
            path.write_text(body)
    if differing and not write:
        print("rerun with --write to accept")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
