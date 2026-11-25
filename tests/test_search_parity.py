"""Parity tests for the ported `search` layer.

Two tiers:

  * committed golden (`tests/fixtures/search/`): a hand-built EGR2 + SQLite
    index and the JSON the 0.9.1 Rust binary emitted for 11 cases. Runs with no
    binary, no corpus walk and no model.
  * live (`$EGR_BIN` set): re-run the binary on the fixture AND on a fresh
    `probe/corpus` index, so the golden can never drift from the oracle.

The vector leg is the stub backend on purpose: hash-seeded vectors are
meaningless as quality and deterministic as a fixture. Every score below is
therefore a parity assertion, not a retrieval claim.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pyegr import (
    EmptyQuery,
    IndexEmpty,
    Locator,
    NoLegs,
    NotIndexed,
    SearchIndex,
    UnsupportedDetail,
    VectorFileError,
    VectorIndex,
    fts_query,
    fts_tokens,
    per_file_cap,
    rrf_weighted,
    to_json,
)
from pyegr.search import FusedHit, normalize_query
from pyegr.stub_embedder import query_vector
from tests.fixture_data import (
    CHUNKS,
    FIXTURE_EXPECTED,
    FIXTURE_INDEX,
    build_index,
)

REPO = Path(__file__).resolve().parent.parent
EGR_BIN = os.environ.get("EGR_BIN")
PROBE_CORPUS = REPO / "probe" / "corpus"
PROBE_QUERIES = REPO / "probe" / "queries.tsv"

# Five invented identifier-shaped queries, beside the 49 probe rows.
INVENTED_QUERIES = [
    "getUserById",
    "maxUnavailable",
    "HttpApiClient retry",
    "registry.example.com on-call",
    "EGR2 calibration scales",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _golden() -> list[dict]:
    payload = json.loads(FIXTURE_EXPECTED.read_text())
    return payload["cases"]


def _run_ours(case: dict, index: Path) -> dict:
    with SearchIndex(index) as idx:
        result = idx.search(
            str(case["query"]),
            query_vector(str(case["query"])),
            k=int(case["k"]),
            per_file=int(case["per_file"]),
            vec_weight=float(case["vector_weight"]),
            lex_weight=float(case["lexical_weight"]),
            detail=str(case["detail"]),
        )
        return to_json(result)


def _assert_same_payload(ours: dict, golden: dict) -> None:
    assert ours["query"] == golden["query"]
    assert ours["k"] == golden["k"]
    assert ours["files"] == golden["files"], f"files for {golden['query']!r}"
    assert ours["suppressed_same_file"] == golden["suppressed_same_file"]
    a, b = ours["results"], golden["results"]
    assert len(a) == len(b), f"{len(a)} hits vs {len(b)} for {golden['query']!r}"
    for mine, want in zip(a, b):
        assert mine["rank"] == want["rank"]
        assert mine["path"] == want["path"]
        assert mine["line"] == want["line"]
        assert mine["line_end"] == want["line_end"]
        assert mine["legs"] == want["legs"]
        # The wire prints 4 decimals; the Rust f32 and our f32 differ by
        # summation order only (measured <= 3e-8 raw). A value within an ulp
        # of the 4-dp boundary can therefore print one digit apart, so the
        # honest assertion is: same rendered number, and the raw delta is
        # bounded by half a wire unit.
        for key, places in (("cosine", 4), ("bm25", 4), ("rrf", 6)):
            got, exp = mine[key], want[key]
            if got is None or exp is None:
                assert got is None and exp is None, (key, got, exp)
                continue
            assert f"{got:.{places}f}" == f"{exp:.{places}f}", (key, got, exp)
            assert abs(got - exp) <= 0.5 * 10**-places + 1e-9, (key, got, exp)
        if "match" in want:
            assert "match" in mine, f"match missing at rank {want['rank']}"
            assert mine["match"] == want["match"], f"match at rank {want['rank']}"
        else:
            assert "match" not in mine, f"unexpected match at rank {want['rank']}"
        if "body" in want:
            assert mine.get("body") == want["body"]


def _scalar_cosine(index: VectorIndex, row: int, q: np.ndarray) -> float:
    """Independent f32 reference: the exact expression `scan_inner` evaluates."""
    raw = index.raw_row(row)
    scales = index.scales()
    dot = np.float32(0.0)
    vn = np.float32(0.0)
    for i, byte in enumerate(raw):
        v = np.float32(
            np.float32(np.float32(int(byte)) / np.float32(127.0)) * scales[i]
        )
        dot = np.float32(dot + np.float32(q[i] * v))
        vn = np.float32(vn + np.float32(v * v))
    if vn <= 0.0:
        return 0.0
    return float(dot / np.float32(np.sqrt(vn)))


def _oracle(egr: str, root: Path, case: dict) -> dict:
    cmd = [
        egr,
        "search",
        str(case["query"]),
        "--root",
        str(root),
        "--json",
        "--embedder",
        "stub",
        "--no-daemon",
        "--k",
        str(case["k"]),
        "--per-file",
        str(case["per_file"]),
        "--detail",
        str(case["detail"]),
        "--vector-weight",
        str(case["vector_weight"]),
        "--lexical-weight",
        str(case["lexical_weight"]),
    ]
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    for hit in payload["results"]:
        hit.pop("stale", None)
        hit.pop("indexed_mtime", None)
    payload.pop("timings_ms", None)
    return payload


def _normalized_case(entry: dict) -> dict:
    return {
        "query": entry["query"],
        "k": entry["k"],
        "per_file": entry["per_file"],
        "detail": entry["detail"],
        "vector_weight": entry["vector_weight"],
        "lexical_weight": entry["lexical_weight"],
    }


# ---------------------------------------------------------------------------
# committed golden — no binary needed
# ---------------------------------------------------------------------------


def test_fixture_cases_match_golden(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    for entry in _golden():
        case = _normalized_case(entry)
        ours = _run_ours(case, tmp_path / "index")
        _assert_same_payload(ours, entry["result"])


def test_fixture_index_is_reproducible(tmp_path: Path) -> None:
    build_index(tmp_path / "index")
    for name in ("index.db", "vectors.bin"):
        committed = (FIXTURE_INDEX / name).read_bytes()
        rebuilt = (tmp_path / "index" / name).read_bytes()
        assert committed == rebuilt, f"{name} drifted from tests/fixture_data.py"


def test_per_file_cap_backfills_on_a_real_tree() -> None:
    """Gate: one file holds 3 of the top 10; per-file 1 pushes two to the tail."""
    entry = next(e for e in _golden() if e["per_file"] == 1)
    result = entry["result"]
    paths = [hit["path"] for hit in result["results"]]
    assert paths.count("alpha.rs") == 3, "fixture must put 3 alpha.rs chunks in k"
    assert result["suppressed_same_file"] == 4
    # alpha.rs keeps rank 1; its other two chunks are backfilled after the
    # first occurrence of every other file (the search contract: reorder, never
    # lose recall).
    assert paths[0] == "alpha.rs"
    assert paths[-2:] == ["alpha.rs", "alpha.rs"]
    assert len(paths) == 9


# ---------------------------------------------------------------------------
# scan numerics
# ---------------------------------------------------------------------------


def test_scan_matches_scalar_f32_reference() -> None:
    """Raw cosine agrees with the Rust loop to <= 1e-6 (measured ~3e-8).

    The wire rounds to 4 decimals, which is 5e-5 of resolution, so this is the
    only place a 1e-6 statement is even observable.
    """
    q = normalize_query(query_vector("signing key rotation"))
    with VectorIndex(FIXTURE_INDEX / "vectors.bin") as vi:
        hits = vi.scan(q, 10)
        assert len(hits) == len(CHUNKS)
        rowids = vi.rowids()
        for rowid, score in hits:
            row = int(np.flatnonzero(rowids == rowid)[0])
            assert abs(score - _scalar_cosine(vi, row, q)) <= 1e-6


def test_scan_order_is_score_desc_then_row_asc() -> None:
    # A query equal to one row must rank that row first.
    with VectorIndex(FIXTURE_INDEX / "vectors.bin") as vi:
        target = vi.dequant_row(2)
        hits = vi.scan(normalize_query(target.astype(np.float32)), 3)
        assert hits[0][0] == 3, "row 2 maps to chunk id 3 and must rank first"
        scores = [s for _, s in hits]
        assert scores == sorted(scores, reverse=True)


def test_truncated_vector_file_errors_at_open(tmp_path: Path) -> None:
    src = (FIXTURE_INDEX / "vectors.bin").read_bytes()
    bad = tmp_path / "vectors.bin"
    bad.write_bytes(src[:38])
    with pytest.raises(VectorFileError, match="truncated|corrupt"):
        VectorIndex(bad)


# ---------------------------------------------------------------------------
# fusion and cap semantics (ported from src/search.rs tests)
# ---------------------------------------------------------------------------


def test_fts_query_quotes_and_prefixes() -> None:
    assert fts_query("html.parser on-call registry.example.com") == (
        '"html"* "parser"* "on"* "call"* "registry"* "example"* "com"*'
    )
    assert fts_query("getUserById") == '"getUserById"*'
    assert fts_query("!!!") == ""
    assert fts_tokens("maxUnavailable_2") == ["maxUnavailable_2"]


def test_rrf_legs_stay_separate() -> None:
    lex = [(100 + i, 1.0) for i in range(7)] + [(9, 0.1)]
    both = rrf_weighted([(9, 0.1)], lex, 10, 1.0, 1.0)
    hit9 = next(h for h in both if h.id == 9)
    assert (hit9.leg_vec, hit9.leg_lex) == (1, 8)
    single = rrf_weighted([(1, 0.9)], [(2, 4.2)], 10, 1.0, 1.0)
    one = next(h for h in single if h.id == 1)
    assert one.leg_lex is None
    # RRF alone ranks the worse both-legs hit above the perfect vector hit.
    assert hit9.rrf > one.rrf


def test_rrf_zero_vector_weight_ranks_lexical_only() -> None:
    lex = [(7, 9.5), (3, 5.0), (11, 1.0)]
    fused = rrf_weighted([], lex, 10, 0.0, 1.0)
    assert [h.id for h in fused] == [7, 3, 11]
    assert all(h.leg_vec is None and h.leg_lex is not None for h in fused)
    empty_vec = rrf_weighted([], lex, 10, 1.0, 1.0)
    assert all(h.leg_vec is None for h in empty_vec)


def test_per_file_cap_backfills_unit() -> None:
    fused = [
        FusedHit(id=i, rrf=1.0 / (60.0 + i), leg_vec=i + 1, leg_lex=None)
        for i in range(10)
    ]
    path_of = lambda cid: "a.rs" if cid < 5 else "b.rs"  # noqa: E731
    out, suppressed = per_file_cap(fused, path_of, 3)
    assert [h.id for h in out] == [0, 1, 2, 5, 6, 7, 3, 4, 8, 9]
    assert suppressed == 4
    assert len(out) == 10, "backfill must restore the full k"


def test_per_file_zero_is_identity() -> None:
    fused = [FusedHit(id=i, rrf=0.1, leg_vec=None, leg_lex=i + 1) for i in range(5)]
    out, suppressed = per_file_cap(fused, lambda _cid: "same.rs", 0)
    assert suppressed == 0
    assert [h.id for h in out] == list(range(5))


# ---------------------------------------------------------------------------
# failure shapes
# ---------------------------------------------------------------------------


def test_empty_query_is_an_error(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    with SearchIndex(tmp_path / "index") as idx:
        with pytest.raises(EmptyQuery):
            idx.search("   ", query_vector("x"))


def test_both_weights_zero_is_an_error(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    with SearchIndex(tmp_path / "index") as idx:
        with pytest.raises(NoLegs):
            idx.search("token", query_vector("token"), vec_weight=0.0, lex_weight=0.0)


def test_missing_index_does_not_create_state(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    with pytest.raises(NotIndexed):
        SearchIndex.open_root(root)
    assert not (root / "egr").exists(), "a read must never create <root>/egr/"


def test_empty_index_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "egr").mkdir()
    db = tmp_path / "egr" / "index.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT, start_line INTEGER,"
        " end_line INTEGER, mtime INTEGER, size INTEGER, hash TEXT);"
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='porter unicode61');"
    )
    conn.close()
    # Vector file must still be valid for open() to be reached.
    from tests.fixture_data import vector_bytes

    (tmp_path / "egr" / "vectors.bin").write_bytes(
        vector_bytes(np.zeros((0, 256), dtype=np.float32))
    )
    with SearchIndex(tmp_path / "egr") as idx:
        with pytest.raises(IndexEmpty):
            idx.search("token", query_vector("token"))


def test_snippet_line_is_located_inside_the_chunk(tmp_path: Path) -> None:
    """`match.line` is the located line, `line` the chunk start; the quote is
    that body line verbatim. The two line numbers are the whole point of the
    module, so the fixture pins them apart."""
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    with SearchIndex(tmp_path / "index") as idx:
        result = idx.search(
            "the", query_vector("the"), k=10, per_file=1, detail="snippet"
        )
    hit = next(h for h in result.results if h.chunk_id == 3)
    assert hit.match is not None
    assert (hit.line, hit.line_end) == (9, 12)
    assert hit.match.line == 9, "the term sits on the chunk's first line here"
    assert hit.match.locator is Locator.TERM
    assert hit.match.quote == (
        "the rollout waits for maxUnavailable pods before continuing"
    )
    assert hit.match.quote_truncated is False
    # A vector-only hit carries a preview and NO quote: there is no honest line.
    preview = next(
        h for h in result.results if h.match is not None and h.leg_lexical is None
    )
    assert preview.match is not None
    assert preview.match.locator is Locator.PREVIEW
    assert preview.match.quote is None
    assert preview.match.synthetic is True


def test_snippet_reads_bodies_but_never_emits_them(tmp_path: Path) -> None:
    """`body` belongs to `--detail full`; snippet reads the body to locate a
    line and must not put 2 KB of chunk text on the wire."""
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    with SearchIndex(tmp_path / "index") as idx:
        snippet = idx.search("token", query_vector("token"), detail="snippet")
        full = idx.search("token", query_vector("token"), detail="full")
    assert all(hit.match is not None and hit.body is None for hit in snippet.results)
    assert all(hit.match is None and hit.body is not None for hit in full.results)


# ---------------------------------------------------------------------------
# --path scoping
# ---------------------------------------------------------------------------


def _index_with_absolute_paths(tmp_path: Path) -> Path:
    """The fixture index, but every stored path is a REAL absolute file.

    `--path` canonicalizes before scoping (`fs::canonicalize` in the oracle), so
    a scope only matches when the file exists on disk. The fixture's portable
    relative paths cannot exercise that, which is exactly why this rewrites
    them under an existing tree.
    """
    root = tmp_path / "tree"
    root.mkdir()
    for rel in ("alpha.rs", "docs/beta.md", "gamma.py", "delta.txt", "eps.log"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("placeholder\n")
    shutil.copytree(FIXTURE_INDEX, root / "egr")
    conn = sqlite3.connect(root / "egr" / "index.db")
    try:
        for rel in ("alpha.rs", "docs/beta.md", "gamma.py", "delta.txt", "eps.log"):
            conn.execute(
                "UPDATE chunks SET path=? WHERE path=?", (str(root / rel), rel)
            )
        conn.commit()
    finally:
        conn.close()
    return root


def test_path_scope_directory_and_file_select_the_same_rows(tmp_path: Path) -> None:
    root = _index_with_absolute_paths(tmp_path)
    with SearchIndex(root / "egr") as idx:
        every = idx.search("signing key rotation", query_vector("signing key rotation"))
        by_file = idx.search(
            "signing key rotation",
            query_vector("signing key rotation"),
            scope=str(root / "alpha.rs"),
        )
        by_dir = idx.search(
            "signing key rotation",
            query_vector("signing key rotation"),
            scope=str(root / "docs"),
        )
    assert {h.path for h in by_file.results} == {str(root / "alpha.rs")}
    assert {h.path for h in by_dir.results} == {str(root / "docs" / "beta.md")}
    # Same RELATIVE order as the unscoped run: scoping removes candidates, it
    # does not re-rank the survivors.
    alpha_ranks = [h.rank for h in by_file.results]
    alpha_ids = [h.chunk_id for h in by_file.results]
    assert alpha_ids == [h.chunk_id for h in every.results if h.chunk_id in alpha_ids]
    assert alpha_ranks == list(range(1, len(alpha_ids) + 1))


def test_path_scope_outside_the_root_is_empty_not_an_error(tmp_path: Path) -> None:
    """An existing scope that holds no chunk answers `results: []`, exit 0.

    The oracle canonicalizes the scope and then matches it against stored
    paths; an outside path is well formed and simply matches nothing (S8 is
    about a VANISHED path, and that is the CLI's warning path).
    """
    root = _index_with_absolute_paths(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with SearchIndex(root / "egr") as idx:
        result = idx.search(
            "signing key rotation",
            query_vector("signing key rotation"),
            scope=str(elsewhere),
        )
    assert result.results == []
    assert result.files == 0
    assert result.timings.vector_scan >= 0  # stages still reported


def test_unknown_detail_is_refused(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_INDEX, tmp_path / "index")
    with SearchIndex(tmp_path / "index") as idx:
        with pytest.raises(UnsupportedDetail):
            idx.search("token", query_vector("token"), detail="everything")


# ---------------------------------------------------------------------------
# live parity — requires the Rust oracle
# ---------------------------------------------------------------------------


needs_egr = pytest.mark.skipif(
    not EGR_BIN or not Path(str(EGR_BIN)).is_file(),
    reason="set $EGR_BIN to the Rust egr binary for live parity",
)


@needs_egr
def test_live_parity_fixture(tmp_path: Path) -> None:
    shutil.copytree(FIXTURE_INDEX, tmp_path / "egr")
    root = tmp_path
    for entry in _golden():
        case = _normalized_case(entry)
        ours = _run_ours(case, root / "egr")
        live = _oracle(str(EGR_BIN), root, case)
        _assert_same_payload(ours, live)
        _assert_same_payload(live, entry["result"])


@needs_egr
def test_live_parity_probe_corpus(tmp_path: Path) -> None:
    """Gate: >= 25 probe queries, same hits, order and legs, plus 5 invented."""
    assert PROBE_CORPUS.is_dir() and PROBE_QUERIES.is_file()
    root = tmp_path / "corpus"
    shutil.copytree(PROBE_CORPUS, root)
    egr = str(EGR_BIN)
    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    proc = subprocess.run(
        [egr, "index", str(root), "--embedder", "stub", "--no-daemon", "--quiet"],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)

    rows = [
        line.split("\t")
        for line in PROBE_QUERIES.read_text().splitlines()[1:]
        if line.strip()
    ]
    queries = [row[2] for row in rows if len(row) >= 3] + INVENTED_QUERIES
    assert len(queries) >= 25

    with SearchIndex.open_root(root) as idx:
        for query in queries:
            case = {
                "query": query,
                "k": 10,
                "per_file": 3,
                "detail": "paths",
                "vector_weight": 1.0,
                "lexical_weight": 1.0,
            }
            ours = to_json(
                idx.search(
                    query,
                    query_vector(query),
                    k=10,
                    per_file=3,
                    detail="paths",
                )
            )
            _assert_same_payload(ours, _oracle(egr, root, case))
