"""Ceremony parity: the Rust binary is the oracle.

Two layers, same shape as ``test_chunker_parity.py``:

* ``tests/fixtures/ceremony_golden.json`` — captured from egr 0.9.1 through a
  frame-logging socket proxy (the client applies ceremony before the wire),
  so the suite runs with no binary and no model;
* live parity against ``$EGR_BIN`` over a temp tree, gated on the binary and
  (for the decorator kinds) on the weights being on disk.

Live coverage is document + digest. Query/pair strings only exist on the
daemon wire; the fixture carries them, captured once from the real client.
"""

import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import blake3  # noqa: E402

from pyegr.ceremony import (  # noqa: E402
    CeremonyError,
    Kind,
    _DEFAULT_CHUNK_MAX_CHARS,
    _DEFAULT_CHUNK_OVERLAP_LINES,
    _document_title,
    _env_usize,
    document,
    document_digest,
    pair,
    query,
)

HERE = pathlib.Path(__file__).resolve().parent
GOLDEN = HERE / "fixtures" / "ceremony_golden.json"
KNOBS = (
    "EGR_DOC_TITLE",
    "EGR_QUERY_TASK",
    "EGR_CHUNK_MAX_CHARS",
    "EGR_CHUNK_OVERLAP_LINES",
)


def _golden() -> dict:
    return json.loads(GOLDEN.read_text())


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in KNOBS:
        monkeypatch.delenv(k, raising=False)


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


# ---------------------------------------------------------------------------
# Committed golden (no binary)
# ---------------------------------------------------------------------------


def test_document_matches_oracle() -> None:
    cases = _golden()["document"]
    assert cases, "fixture is empty"
    for c in cases:
        assert document(Kind(c["kind"]), c["doc_title"], c["path"], c["body"]) == c["expected"], (
            c["kind"],
            c["doc_title"],
            c["path"],
        )


def test_query_matches_oracle() -> None:
    for c in _golden()["query"]:
        assert query(Kind(c["kind"]), c["query_task"], c["query"]) == c["expected"], (
            c["kind"],
            c["query_task"],
            c["query"],
        )


def test_pair_matches_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    for c in _golden()["pair"]:
        _clear(monkeypatch)
        monkeypatch.setenv("EGR_DOC_TITLE", c["doc_title"])
        monkeypatch.setenv("EGR_QUERY_TASK", c["query_task"])
        assert pair(Kind(c["kind"]), c["query"], c["path"], c["body"]) == tuple(
            c["expected"]
        ), (c["kind"], c["doc_title"], c["query_task"], c["path"])


def test_digest_matches_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    for c in _golden()["digest"]:
        _clear(monkeypatch)
        for k, v in c["env"].items():
            monkeypatch.setenv(k, v)
        assert document_digest(Kind(c["kind"])) == c["expected"], (c["kind"], c["env"])


# ---------------------------------------------------------------------------
# Contract edges the fixture pins indirectly
# ---------------------------------------------------------------------------


def test_judge_has_no_single_string_templates() -> None:
    with pytest.raises(CeremonyError):
        document(Kind.Judge, "file", "/x/a.rs", "body")
    with pytest.raises(CeremonyError):
        query(Kind.Judge, "code retrieval", "q")


def test_digest_refuses_non_index_kinds() -> None:
    for kind in (Kind.Judge, Kind.Static):
        with pytest.raises(CeremonyError):
            document_digest(kind)


def test_static_is_raw_both_ways() -> None:
    assert document(Kind.Static, "file", "/x/é.rs", "body") == "body"
    assert query(Kind.Static, "code retrieval", "q") == "q"
    assert pair(Kind.Static, "q", "/x/a.rs", "doc") == ("q", "doc")
    assert not Kind.Static.is_embedder()
    assert Kind.Static.as_str() == "static"


def test_judge_pair_is_raw() -> None:
    assert pair(Kind.Judge, "q", "/x/a.rs", "doc") == ("q", "doc")


def test_from_model_id_resolves_every_shipped_shape() -> None:
    assert Kind.from_model_id("stub-256") is Kind.Stub
    assert Kind.from_model_id("f2llm-80m-q8:aa:bb") is Kind.F2llm
    assert Kind.from_model_id("gemma-2-q8:aa:bb") is Kind.Gemma
    assert Kind.from_model_id("hs-rerank-1:aa:bb") is Kind.Judge
    assert Kind.from_model_id("potion-code-16m-v2:aa:bb") is Kind.Static
    assert Kind.from_model_id("future-m8:aa") is Kind.Stub


def test_pair_unset_env_keeps_the_rust_empty_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """``pair`` is not ``Ceremony::from_env``.

    The Rust free function reads the env with ``unwrap_or_default()`` (empty
    task/title), while ``Ceremony::from_env`` defaults to ``code retrieval`` /
    ``file``. The shipped CosineJudge path uses the latter, so this asymmetry
    is unobservable through the binary and is ported from source.
    """
    _clear(monkeypatch)
    assert pair(Kind.F2llm, "q", "/x/a.rs", "body") == ("Instruct: \nQuery: q", "body")
    assert pair(Kind.Gemma, "q", "/x/a.rs", "body") == (
        "task:  | query: q",
        "title: a.rs | text: body",
    )


@pytest.mark.parametrize(
    ("path", "doc_title", "want"),
    [
        ("/x/auth.rs", "file", "auth.rs"),
        ("/x/auth.rs", "parent", "x/auth.rs"),
        ("/x/auth.rs", "", "auth.rs"),
        ("auth.rs", "parent", "auth.rs"),
        ("/auth.rs", "parent", "auth.rs"),
        ("/x/", "parent", "x"),
        ("a/b/.", "parent", "a/b"),
        ("a/./b", "parent", "a/b"),
        ("a//b", "parent", "a/b"),
        ("dir/../file", "parent", "file"),
        ("/", "parent", "/"),
        ("sub/é.rs", "parent", "sub/é.rs"),
        ("/tmp/naïve—café.txt", "parent", "tmp/naïve—café.txt"),
    ],
)
def test_document_title_matches_rust_path_rules(path: str, doc_title: str, want: str) -> None:
    assert _document_title(path, doc_title) == want


@pytest.mark.parametrize(
    ("raw", "want"),
    [("500", 500), ("+500", 500), ("1000", 1000), ("20000", 20000),
     ("", 2000), (" 500", 2000), ("05", 2000), ("499", 2000),
     ("20001", 2000), ("1_000", 2000), ("-5", 2000), ("abc", 2000)],
)
def test_env_usize_mirrors_rust_parse(raw: str, want: int) -> None:
    os.environ["EGR_CHUNK_MAX_CHARS"] = raw
    try:
        assert _env_usize("EGR_CHUNK_MAX_CHARS", 500, 20_000, 2000) == want
    finally:
        del os.environ["EGR_CHUNK_MAX_CHARS"]


def test_chunker_defaults_are_the_same_numbers() -> None:
    """Two fallback constants, one owner: drift is loud here, not silent."""
    chunker = pytest.importorskip("pyegr.chunker")
    assert _DEFAULT_CHUNK_MAX_CHARS == chunker.CHUNK_MAX_CHARS
    assert _DEFAULT_CHUNK_OVERLAP_LINES == chunker.CHUNK_OVERLAP_LINES


# ---------------------------------------------------------------------------
# Live parity against $EGR_BIN
# ---------------------------------------------------------------------------


def _egr(args: list[str], env_extra: dict[str, str], timeout: int = 600) -> subprocess.CompletedProcess:
    exe = _binary()
    if exe is None:  # callers guard this; ty cannot see through the helper
        raise RuntimeError("no egr binary to act as oracle")
    env = {k: v for k, v in os.environ.items() if k not in KNOBS and k != "ORT_DYLIB_PATH"}
    env.update(env_extra)
    env["EGR_NO_DAEMON"] = "1"
    return subprocess.run(
        [exe, *args], capture_output=True, text=True, timeout=timeout, env=env
    )


def _write_tree(root: pathlib.Path) -> pathlib.Path:
    tree = root / "corpus"
    (tree / "sub").mkdir(parents=True)
    (tree / "a.rs").write_text("pub fn main() { println!(\"hi\"); }\n")
    (tree / "b.md").write_text("# Notes\n\nSome prose.\n")
    (tree / "naïve—café.txt").write_text("Café ünïcode 🚀\nsecond line\n")
    (tree / "sub" / "é.rs").write_text("fn é() {}\n")
    return tree


def _read_index(root: pathlib.Path) -> tuple[str, set[str], list[tuple[str, str]]]:
    db = sqlite3.connect(root / "egr" / "index.db")
    try:
        row = db.execute("select distinct ceremony from files").fetchone()
        if row is None:
            raise AssertionError(f"no ceremony rows in {root}/egr/index.db")
        digest = row[0]
        keys = {k for (k,) in db.execute("select key from chunk_vectors")}
        rows = db.execute(
            "select c.path, f.c0 from chunks c join chunks_fts_content f on f.id=c.id order by c.id"
        ).fetchall()
        return digest, keys, rows
    finally:
        db.close()


@pytest.mark.skipif(_binary() is None, reason="no egr binary to act as oracle")
def test_live_stub_digest_and_documents(tmp_path: pathlib.Path) -> None:
    tree = _write_tree(tmp_path)
    for i, env_extra in enumerate((
        {},
        {"EGR_DOC_TITLE": "parent"},
        {"EGR_CHUNK_MAX_CHARS": "1000"},
        {"EGR_CHUNK_OVERLAP_LINES": "5"},
    )):
        root = tmp_path / f"root-{i}"
        root.mkdir(parents=True)
        p = _egr(["index", str(tree), "--root", str(root), "--embedder", "stub", "--json"], env_extra)
        assert p.returncode == 0, p.stderr
        digest, keys, rows = _read_index(root)
        with pytest.MonkeyPatch.context() as mp:
            for k in KNOBS:
                mp.delenv(k, raising=False)
            for k, v in env_extra.items():
                mp.setenv(k, v)
            assert digest == document_digest(Kind.Stub), env_extra
        doc_title = env_extra.get("EGR_DOC_TITLE", "file")
        assert rows, "stub index wrote no chunks"
        for path, body in rows:
            text = document(Kind.Stub, doc_title, path, body)
            assert blake3.blake3(text.encode()).hexdigest() in keys, path


def _f2llm_index(root: pathlib.Path, tree: pathlib.Path, env_extra: dict[str, str]) -> bool:
    p = _egr(["index", str(tree), "--root", str(root), "--embedder", "f2llm", "--json"], env_extra)
    if p.returncode != 0:
        low = p.stderr.lower()
        if "not found" in low or "missing" in low:
            return False
    assert p.returncode == 0, p.stderr
    return True


@pytest.mark.skipif(_binary() is None, reason="no egr binary to act as oracle")
def test_live_f2llm_documents_and_digests(tmp_path: pathlib.Path) -> None:
    """Skips when the f2llm weights are absent; 4 files, ~6 embeddings."""
    tree = _write_tree(tmp_path)
    for i, env_extra in enumerate(({}, {"EGR_DOC_TITLE": "parent"}, {"EGR_DOC_TITLE": "none"})):
        root = tmp_path / f"f2-{i}"
        root.mkdir(parents=True)
        if not _f2llm_index(root, tree, env_extra):
            raise pytest.skip.Exception("f2llm weights are not on disk")
        digest, keys, rows = _read_index(root)
        # The binary's Config::apply() maps "none" to the backend's "" before
        # ceremony runs; the library reads the resolved value, so mirror that.
        raw_title = env_extra.get("EGR_DOC_TITLE")
        doc_title = "file" if raw_title is None else ("" if raw_title == "none" else raw_title)
        with pytest.MonkeyPatch.context() as mp:
            for k in KNOBS:
                mp.delenv(k, raising=False)
            mp.setenv("EGR_DOC_TITLE", doc_title)
            assert digest == document_digest(Kind.F2llm), env_extra
        for path, body in rows:
            text = document(Kind.F2llm, doc_title, path, body)
            assert blake3.blake3(text.encode()).hexdigest() in keys, (doc_title, path)
