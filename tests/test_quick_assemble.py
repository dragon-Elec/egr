"""`quick`'s pure core: the rerank slice, the strict per-file cap, the union
and the `--json` envelope.

Every envelope assertion here is against JSON the 0.9.1 oracle actually
emitted (`tests/fixtures/quick/`, captured on a 3-file tree). Values that
need a model differ by construction -- the port has none yet -- so the gate is
the SHAPE: top-level order, result-row order, and the order inside `legs`,
`skipped` and `timings_ms`. Byte-for-byte values land with the model halves.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from pyegr.quick import (
    MODE_RERANK,
    MODE_STATIC_ONLY,
    SLICE_WORDS,
    Outcome,
    QuickChunk,
    QuickTimings,
    Rerank,
    Skips,
    assemble,
    cap_paths,
    context_mode,
    context_text,
    judge_per_file,
    judge_per_file_cap,
    slice_words,
    to_json,
)
from pyegr.route import EMPTY_QUERY, RAN, SKIPPED, Overrides, plan_with
from pyegr.search import FusedHit

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "quick"

#: The `quick --json` top-level order, spelled out because it is the contract a
#: parser sees (`CLI.md`) and a fixture-diff would only catch it by accident.
TOP_LEVEL_ORDER = (
    "query",
    "k",
    "mode",
    "locator",
    "judge",
    "est_seconds",
    "files",
    "suppressed_same_file",
    "skipped",
    "results",
    "timings_ms",
)
ROW_ORDER = (
    "rank",
    "path",
    "line",
    "line_end",
    "legs",
    "cosine",
    "cosine_source",
    "bm25",
    "bm25_state",
    "rrf",
)


def _chunks() -> list[QuickChunk]:
    """Four chunks over three paths, so a cap of 1 has something to drop."""
    return [
        QuickChunk("/t/a.rs", 1, 10, "alpha body\nsecond line\n"),
        QuickChunk("/t/a.rs", 11, 20, "beta body\n"),
        QuickChunk("/t/b.rs", 1, 5, "gamma body\n"),
        QuickChunk("/t/c.rs", 1, 5, "delta body\n"),
    ]


def _plan(n_chunks: int = 4, *, fast: bool = False, overrides: Overrides | None = None):
    return plan_with(
        "how does the chunker split words",
        fast=fast,
        overrides=overrides,
        n_chunks=n_chunks,
    )


def _assemble(
    *,
    static_hits: list[tuple[int, float]] | None = None,
    bm25_hits: list[tuple[int, float]] | None = None,
    rerank: Rerank | None = None,
    k: int = 3,
    per_file: int = 1,
    plan=None,
    fts_q: str = "",
) -> Outcome:
    chunks = _chunks()
    return assemble(
        chunks=chunks,
        static_hits=static_hits
        if static_hits is not None
        else [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6)],
        bm25_hits=bm25_hits or [],
        plan=plan or _plan(len(chunks)),
        fts_q=fts_q,
        k=k,
        per_file=per_file,
        est_chunks=len(chunks),
        rerank=rerank,
    )


# ---------------------------------------------------------------------------
# slice_words -- the judge's input, and why citations are previews
# ---------------------------------------------------------------------------


def _n_words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_slice_keeps_the_first_110_words() -> None:
    body = _n_words(500)
    sliced = slice_words(body, SLICE_WORDS)
    assert sliced.split() == _n_words(110).split()
    assert "w110" not in sliced.split()


def test_slice_of_a_short_body_is_the_body() -> None:
    body = _n_words(25)
    assert slice_words(body, SLICE_WORDS) == body


def test_slice_never_contains_a_newline() -> None:
    # The join is on ' ', which is exactly why a token scan over a slice could
    # only ever report the chunk's first line (see render.snippet_for). The
    # judge's text is therefore newline-free for EVERY body, including ones
    # that are nothing but newlines and tabs.
    bodies = [
        "a\nb\nc",
        "a\r\nb\r\nc",
        "\n\n\n",
        "one\ttwo\n  three   four\n",
        _n_words(500).replace(" ", "\n", 400),
    ]
    for body in bodies:
        assert "\n" not in slice_words(body, SLICE_WORDS)
        assert "\r" not in slice_words(body, SLICE_WORDS)


def test_slice_zero_is_the_whole_chunk() -> None:
    body = "a\nb\nc"
    assert slice_words(body, 0) == body
    assert slice_words(_n_words(500), 0) == _n_words(500)


def test_slice_splits_on_rust_whitespace_not_python_whitespace() -> None:
    # U+001C..U+001F are whitespace to `str.split()` and NOT to Rust's
    # `split_whitespace()`, so `str.split()` would hand the judge different
    # text for a body carrying ASCII record separators.
    assert slice_words("a\x1cb", SLICE_WORDS) == "a\x1cb"
    assert slice_words("a\x0cb", SLICE_WORDS) == "a b"  # form feed is shared


def test_slice_collapses_internal_whitespace() -> None:
    assert slice_words("one\ttwo\n  three   four\n", SLICE_WORDS) == "one two three four"
    assert slice_words("", SLICE_WORDS) == ""


# ---------------------------------------------------------------------------
# cap_paths -- strict, no backfill
# ---------------------------------------------------------------------------


def _fused(ids: list[int]) -> list[FusedHit]:
    return [FusedHit(id=i, rrf=1.0 / (60 + i), leg_vec=i, leg_lex=None) for i in ids]


def test_per_file_cap_drops_the_repeats_without_backfilling() -> None:
    # One path owns 3 of the top 10; `--per-file 1` keeps 1 and suppresses 2.
    ids = list(range(1, 11))
    paths = {1: "x", 2: "x", 3: "x", 4: "y", 5: "z", 6: "w", 7: "v", 8: "u", 9: "t", 10: "s"}
    kept, suppressed = cap_paths(_fused(ids), paths.get, 1)
    assert [h.id for h in kept] == [1, 4, 5, 6, 7, 8, 9, 10]
    assert suppressed == 2
    assert len(kept) + suppressed == 10


def test_per_file_cap_two_keeps_two_of_three() -> None:
    ids = list(range(1, 11))
    paths = {1: "x", 2: "x", 3: "x", 4: "y", 5: "z", 6: "w", 7: "v", 8: "u", 9: "t", 10: "s"}
    kept, suppressed = cap_paths(_fused(ids), paths.get, 2)
    assert [h.id for h in kept] == [1, 2, 4, 5, 6, 7, 8, 9, 10]
    assert suppressed == 1


def test_per_file_cap_zero_is_identity() -> None:
    ids = list(range(1, 11))
    kept, suppressed = cap_paths(_fused(ids), {}.get, 0)
    assert [h.id for h in kept] == ids
    assert suppressed == 0


def test_unmappable_id_is_kept_and_never_consumes_a_budget() -> None:
    kept, suppressed = cap_paths(_fused([1, 2, 3]), {1: "a", 3: "a"}.get, 1)
    assert [h.id for h in kept] == [1, 2]
    assert suppressed == 1


# ---------------------------------------------------------------------------
# assemble -- union, cap, k
# ---------------------------------------------------------------------------


def test_assemble_caps_and_counts_files() -> None:
    out = _assemble()
    # union order 1,2,3,4 -> cap 1 drops chunk 2 (same path as 1) -> k=3.
    assert [(r.path, r.line) for r in out.results] == [
        ("/t/a.rs", 1),
        ("/t/b.rs", 1),
        ("/t/c.rs", 1),
    ]
    assert out.suppressed_same_file == 1
    assert out.files == 3
    assert out.mode == MODE_STATIC_ONLY
    assert out.judge is None
    assert [r.cosine for r in out.results] == [0.9, 0.7, 0.6]
    assert {r.cosine_source for r in out.results} == {"static"}
    assert [r.leg_vec for r in out.results] == [1, 3, 4]


def test_default_per_file_is_one() -> None:
    # `--per-file` defaults to 1 for quick (3 for search): a second chunk of a
    # file already in the list is a duplicate answer, not extra recall.
    chunks = _chunks()
    out = assemble(
        chunks=chunks,
        static_hits=[(1, 0.9), (2, 0.8)],
        bm25_hits=[],
        plan=_plan(len(chunks)),
        fts_q="",
        k=10,
        est_chunks=len(chunks),
    )
    assert [r.line for r in out.results] == [1]
    assert out.suppressed_same_file == 1


def test_assemble_k_truncates_after_the_cap() -> None:
    # k is applied LAST: asking for 2 rows after a cap of 2 must not pull the
    # dropped duplicate back in (the backfill `search` does, `quick` must not).
    out = _assemble(per_file=1, k=2)
    assert len(out.results) == 2
    assert out.files == 2
    assert out.suppressed_same_file == 1


def test_static_leg_fills_the_union_before_bm25_gets_a_slot() -> None:
    # `--union-cap 2` with three static hits: the static leg overfills, the
    # truncation cuts it, and a BM25 hit competes only for leftover slots -- it
    # never displaces a static hit.
    out = _assemble(
        static_hits=[(1, 9.0), (2, 8.0), (3, 7.0)],
        bm25_hits=[(3, 5.0), (4, 4.0)],
        plan=_plan(overrides=Overrides(union_cap=2)),
        per_file=0,
        k=10,
    )
    assert [r.path for r in out.results] == ["/t/a.rs", "/t/a.rs"]
    assert [r.leg_vec for r in out.results] == [1, 2]
    assert out.results[0].rrf == pytest.approx(1 / 61)


def test_bm25_only_hit_reaches_the_union_and_reports_state() -> None:
    out = _assemble(
        static_hits=[(1, 0.9)],
        bm25_hits=[(3, 2.5)],
        plan=plan_with("auth_server", n_chunks=4),
        fts_q='"auth_server"*',
    )
    assert out.lexical_state == RAN
    assert [r.path for r in out.results] == ["/t/a.rs", "/t/b.rs"]
    assert out.results[1].leg_vec is None
    assert out.results[1].leg_lex == 1
    assert out.results[1].bm25 == 2.5
    # both-legs bookkeeping: 1/61 + nothing for the static-only first row.
    assert out.results[0].rrf == pytest.approx(1 / 61)


def test_lexical_state_three_ways() -> None:
    skipped = _assemble(fts_q='"ticket"*')
    assert skipped.lexical_state == SKIPPED  # NL plan -> bm25_quota 0
    empty = _assemble(
        plan=plan_with("::", n_chunks=4), fts_q=""
    )
    assert empty.lexical_state == EMPTY_QUERY
    ran = _assemble(
        plan=plan_with("::", n_chunks=4), fts_q='"ticket"*'
    )
    assert ran.lexical_state == RAN


def test_rerank_order_replaces_the_union_order() -> None:
    rr = Rerank(
        order=(3, 2, 0, 1),
        scores={3: 5.0, 2: 1.0, 0: -2.0, 1: -3.0},
        mode=MODE_RERANK,
        judge="hs-rerank-1:aaaa:bbbb",
        judge_source="rerank",
        pairs=4,
    )
    out = _assemble(rerank=rr)
    # cap 1 on the judge's order: c.rs, b.rs, then a.rs chunk 1; chunk 2 dropped.
    assert [(r.path, r.line) for r in out.results] == [
        ("/t/c.rs", 1),
        ("/t/b.rs", 1),
        ("/t/a.rs", 1),
    ]
    assert out.mode == MODE_RERANK
    assert out.judge == "hs-rerank-1:aaaa:bbbb"
    assert [r.cosine for r in out.results] == [5.0, 1.0, -2.0]
    assert {r.cosine_source for r in out.results} == {"rerank"}
    assert out.suppressed_same_file == 1


def test_est_seconds_follows_the_mode_that_ran() -> None:
    # A stub judge that skipped the rerank must not carry the plan's ~1.5 s
    # rerank term: est_seconds describes the work actually done.
    static_only = _assemble(rerank=Rerank(mode=MODE_STATIC_ONLY))
    assert static_only.est_seconds == pytest.approx(4 / 880 + 4 * 8 / 700_000, abs=1e-9)
    reranked = _assemble(rerank=Rerank(order=(0,), mode=MODE_RERANK))
    assert reranked.est_seconds == pytest.approx(1.5 + 0.02 * 4 + 4 / 880 + 4 * 8 / 700_000)


def test_fast_ignores_a_rerank_that_should_not_have_happened() -> None:
    # `--fast` means the judge stage never runs, so its order cannot be applied
    # even if a caller hands one over: the union order stands.
    plan = plan_with("how does the chunker split words", fast=True, n_chunks=4)
    rr = Rerank(order=(3, 0), scores={3: 9.0, 0: 1.0}, mode=MODE_RERANK)
    out = _assemble(plan=plan, rerank=rr)
    assert [r.path for r in out.results] == ["/t/a.rs", "/t/b.rs", "/t/c.rs"]


def test_skips_and_timings_pass_through() -> None:
    timings = QuickTimings(walk=3, static=88, fts=1, judge_load=845, judge=851, total=1800)
    chunks = _chunks()
    out = assemble(
        chunks=chunks,
        static_hits=[(1, 1.0)],
        bm25_hits=[],
        plan=plan_with("how does the chunker split words", n_chunks=4),
        fts_q="",
        k=1,
        per_file=1,
        est_chunks=4,
        skips=Skips(binary=2, failed=1),
        timings=timings,
    )
    assert out.skips == Skips(binary=2, failed=1)
    assert out.timings.judge_load == 845
    assert out.timings.as_json()["total"] == 1800


def test_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError):
        _assemble(rerank=Rerank(mode="static"))


# ---------------------------------------------------------------------------
# The envelope
# ---------------------------------------------------------------------------


def _doc(detail: str, *, rerank: Rerank | None = None) -> dict[str, Any]:
    out = _assemble(rerank=rerank)
    return to_json(out, query="how does the chunker split words", k=3, detail=detail)


def test_top_level_key_order() -> None:
    assert tuple(_doc("paths")) == TOP_LEVEL_ORDER
    assert tuple(_doc("paths")["results"][0]) == ROW_ORDER


def test_detail_paths_has_neither_match_nor_body() -> None:
    row = _doc("paths")["results"][0]  # type: ignore[index]
    assert "match" not in row
    assert "body" not in row


def test_detail_snippet_adds_match_after_rrf() -> None:
    doc = _doc("snippet")
    row = doc["results"][0]  # type: ignore[index]
    assert tuple(row) == ROW_ORDER + ("match",)
    match = row["match"]
    assert tuple(match) == ("line", "text", "synthetic", "locator", "quote", "quote_truncated")
    # The body's first line contains no query token, so this is a preview: the
    # one state that must not claim a located line.
    assert match["locator"] in ("preview", "occurrence")
    assert match["synthetic"] == (match["locator"] == "preview")
    if match["synthetic"]:
        assert match["quote"] is None


def test_detail_full_adds_body_after_rrf() -> None:
    doc = _doc("full")
    row = doc["results"][0]  # type: ignore[index]
    assert tuple(row) == ROW_ORDER + ("body",)
    assert row["body"] == "alpha body\nsecond line\n"


def test_locator_and_judge_are_null_when_absent() -> None:
    doc = _doc("paths")
    assert doc["locator"] is None
    assert doc["judge"] is None


def test_wire_precision() -> None:
    doc = _doc("paths")
    row = doc["results"][0]
    # `{:.4}` for cosine/bm25, `{:.6}` for rrf, `{:.2}` for est_seconds: the
    # oracle prints fixed decimal places, and a raw float would put 17 digits
    # on the wire (1/61 = 0.016393442622950821).
    assert row["rrf"] == 0.016393
    assert doc["est_seconds"] == 0.0
    assert isinstance(doc["est_seconds"], float)


@pytest.mark.parametrize(
    "fixture",
    sorted(FIXTURES.glob("*.json")),
    ids=lambda p: p.stem,
)
def test_envelope_shape_matches_the_oracle(fixture: Path) -> None:
    """Key set AND order, over every banked oracle run.

    The row's `match`/`body` presence selects the detail, so one test covers
    all three rungs of the ladder without the fixture naming them.
    """
    oracle = json.loads(fixture.read_text(encoding="utf-8"))
    first = oracle["results"][0]
    detail = "snippet" if "match" in first else ("full" if "body" in first else "paths")
    doc = _doc(detail)

    assert tuple(doc) == tuple(oracle) == TOP_LEVEL_ORDER
    assert tuple(doc["skipped"]) == tuple(oracle["skipped"])  # type: ignore[arg-type]
    assert tuple(doc["timings_ms"]) == tuple(oracle["timings_ms"])  # type: ignore[arg-type]
    for mine, theirs in zip(doc["results"], oracle["results"], strict=False):  # type: ignore[arg-type]
        assert tuple(mine) == tuple(theirs)
        assert tuple(mine["legs"]) == tuple(theirs["legs"])
        if "match" in theirs:
            assert tuple(mine["match"]) == tuple(theirs["match"])


def test_both_legs_fixture_reports_ran_with_a_lexical_rank() -> None:
    # The oracle's `--bm25-quota 10` run is the only fixture with a populated
    # lexical leg; it is the reference for the `ran` + non-null shape.
    oracle = json.loads((FIXTURES / "static-only-both-legs.json").read_text())
    assert oracle["results"][0]["legs"]["lexical_state"] == "ran"
    assert oracle["results"][0]["legs"]["lexical"] == 1
    assert oracle["results"][0]["bm25"] is not None
    assert oracle["results"][0]["rrf"] == 0.032787  # 1/61 + 1/62


# ---------------------------------------------------------------------------
# Live: the oracle's own key order, when a binary is available
# ---------------------------------------------------------------------------


def _write_tree(root: Path) -> None:
    (root / "auth.rs").write_text(
        "fn exchange(ticket: &str) -> Keys { Keys::from(ticket) }\n", encoding="utf-8"
    )
    (root / "login.ts").write_text(
        "export function loginButton() { return 1; }\n", encoding="utf-8"
    )


def test_live_oracle_key_order(tmp_path: Path) -> None:
    """Run the real binary, `--fast` (no judge), and diff the key order.

    Skipped without `$EGR_BIN`. This is shape parity only: without a model the
    port cannot produce the oracle's values, and this test does not pretend to.
    """
    binary = os.environ.get("EGR_BIN")
    if not binary:
        raise pytest.skip.Exception("set EGR_BIN to the oracle binary for the live half")
    tree = tmp_path / "tree"
    tree.mkdir()
    _write_tree(tree)
    proc = subprocess.run(
        [
            binary,
            "quick",
            "how does the ticket exchange work",
            str(tree),
            "--json",
            "--fast",
            "--k",
            "2",
            "--detail",
            "snippet",
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    oracle = json.loads(proc.stdout)
    doc = _doc("snippet")
    assert tuple(doc) == tuple(oracle)
    assert tuple(doc["skipped"]) == tuple(oracle["skipped"])  # type: ignore[arg-type]
    assert tuple(doc["timings_ms"]) == tuple(oracle["timings_ms"])  # type: ignore[arg-type]
    for mine, theirs in zip(doc["results"], oracle["results"], strict=False):  # type: ignore[arg-type]
        assert tuple(mine) == tuple(theirs)
        assert tuple(mine["legs"]) == tuple(theirs["legs"])


# ---- E1.5 knob: EGR_JUDGE_PER_FILE -----------------------------------------


def test_judge_per_file_zero_is_identity_and_keeps_todays_union() -> None:
    """Off (0/unset) must be byte-identical, not merely equal-ranking."""
    order = [0, 1, 2, 3, 4]
    paths = ["a.rs", "b.rs", "a.rs", "c.rs", "b.rs"]
    assert judge_per_file(order, paths.__getitem__, 0) == order


def test_judge_per_file_keeps_the_first_static_chunk_per_path() -> None:
    order = [0, 1, 2, 3, 4]
    paths = ["a.rs", "b.rs", "a.rs", "c.rs", "b.rs"]
    assert judge_per_file(order, paths.__getitem__, 1) == [0, 1, 3]
    assert judge_per_file(order, paths.__getitem__, 2) == order


def test_judge_per_file_env_defaults_to_shipped_and_rejects_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EGR_JUDGE_PER_FILE", raising=False)
    assert judge_per_file_cap() == 0
    monkeypatch.setenv("EGR_JUDGE_PER_FILE", "1")
    assert judge_per_file_cap() == 1
    monkeypatch.setenv("EGR_JUDGE_PER_FILE", "9")
    with pytest.raises(Exception):
        judge_per_file_cap()


def test_judge_per_file_off_produces_the_same_envelope() -> None:
    """The knob must not touch the shipped path: cap 0 == no call at all."""
    chunks = [
        QuickChunk(path="/t/a.rs", line=1, line_end=3, body="alpha beta"),
        QuickChunk(path="/t/b.rs", line=1, line_end=2, body="gamma"),
        QuickChunk(path="/t/a.rs", line=4, line_end=9, body="delta epsilon"),
    ]
    plan = plan_with("alpha", fast=False, overrides=Overrides(), n_chunks=3)
    kwargs = dict(
        chunks=chunks,
        static_hits=[(1, 0.9), (2, 0.8), (3, 0.7)],
        bm25_hits=[],
        plan=plan,
        fts_q="alpha",
        k=3,
        est_chunks=3,
        per_file=3,
        rerank=Rerank(
            order=(0, 1, 2), scores={0: 1.0, 1: 0.5, 2: 0.9}, mode=MODE_RERANK,
            judge="j", pairs=3,
        ),
    )
    plain = to_json(assemble(**kwargs), query="alpha", k=3, detail="paths")
    trimmed = judge_per_file([0, 1, 2], lambda i: chunks[i].path, 0)
    same = to_json(
        assemble(**{**kwargs, "rerank": Rerank(
            order=tuple(trimmed), scores={0: 1.0, 1: 0.5, 2: 0.9}, mode=MODE_RERANK,
            judge="j", pairs=len(trimmed))}),
        query="alpha", k=3, detail="paths",
    )
    assert json.dumps(plain, sort_keys=True) == json.dumps(same, sort_keys=True)


# ---- E1.1 knob: EGR_CONTEXT ------------------------------------------------


def test_context_off_is_the_identity() -> None:
    body = "pub fn retry() {}\nsecond line"
    assert context_text(body, "/r/lib/retry.rs", "/r", "off") == body


def test_context_path_is_root_relative_one_line() -> None:
    assert context_text("body", "/r/lib/retry.rs", "/r", "path") == "lib/retry.rs\nbody"


def test_context_path_and_title_adds_the_stem() -> None:
    assert (
        context_text("body", "/r/lib/retry.rs", "/r", "path+title")
        == "lib/retry.rs\nretry\nbody"
    )


def test_context_path_truncates_above_sixty_chars_to_two_components() -> None:
    deep = "/r/" + "d" * 40 + "/" + "e" * 40 + "/lib/retry.rs"
    got = context_text("body", deep, "/r", "path")
    assert got == "lib/retry.rs\nbody"
    short = "/r/" + "d" * 20 + "/retry.rs"
    assert context_text("body", short, "/r", "path") == "d" * 20 + "/retry.rs\nbody"


def test_context_bad_mode_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_CONTEXT", "paths")
    with pytest.raises(Exception):
        context_mode()
    monkeypatch.setenv("EGR_CONTEXT", "path")
    assert context_mode() == "path"
