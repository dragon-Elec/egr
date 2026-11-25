"""Predicate and cap parity for `quick`'s router, against `src/quick/route.rs`.

Two corpora, both measured expectations from the Rust oracle:

  * the probe (50 queries) routes **13 identifier / 37 NL**, and that 13 is
    frozen below by MEMBERSHIP, not just by count. The Rust docs warn that the
    count was 18 before the word gate and that the remaining 13 is "not the set
    a reader would assume", so a count-only assertion would pass on a wrong set.
  * CoREB's picked 120-query set routes **120 NL / 0 identifier**. It needs
    pyarrow (present on this box, absent elsewhere), so it skips without it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pyegr.route import (
    DEPTH_IDENT,
    DEPTH_NL,
    DEPTH_NL_LARGE,
    QUOTA_IDENT,
    QUOTA_NL,
    UNION_CAP,
    UNION_CAP_NL_LARGE,
    Overrides,
    identifierish,
    interior_dot,
    nl_deep_enough,
    plan_with,
)

ROOT = Path(__file__).resolve().parents[1]
PROBE_QUERIES = ROOT / "probe" / "queries.tsv"

#: The probe's identifier-routed queries, in TSV order (2026-11-23 behaviour,
#: replayed through this port). 13 rows; `EGR2 calibration scales` is here ONLY
#: because of the acronym branch, and `device descriptor read/64` because of the
#: `/`.
PROBE_IDENTIFIER: tuple[str, ...] = (
    "access_token refresh_token",
    "token_endpoint grant_type",
    "maxUnavailable maxSurge",
    "livenessProbe healthz",
    "docker push registry.example.com",
    "HashMap total_cmp",
    "is_char_boundary",
    "max_chars",
    "EGR2 calibration scales",
    "BeautifulSoup html.parser",
    "localStorage basket",
    "rss_mb latency_ms",
    "device descriptor read/64",
)

#: The controls named in the Rust doc comment: all stay identifier-ish.
IDENTIFIER_CONTROLS: tuple[str, ...] = (
    "getUserById",
    "src/commands/quick.rs",
    "HTTP_502",
    "EGR_NO_DAEMON",
    "EACCES",
    "SIGKILL",
    "max_chars",
    "access_token refresh_token",
    "docker push registry.example.com",
    "HashMap total_cmp",
    "rss_mb latency_ms",
)

#: ... while a question routes NL.
NL_CONTROLS: tuple[str, ...] = (
    "Where is the config file?",
    "how does the chunker split words",
)


def _probe_queries() -> list[str]:
    rows = [
        line.rstrip("\n").split("\t")
        for line in PROBE_QUERIES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Schema check first: `stratum, category, query, expected_path`, so a
    # column misread fails here instead of silently replaying paths.
    assert all(len(r) == 4 for r in rows), "probe/queries.tsv is not 4 columns"
    return [r[2] for r in rows]


def _coreb_picked(limit: int = 120) -> list[str]:
    """CoREB's picked set: first `limit` `language_constraint == "none"`
    queries whose qrels touch a doc in the shipped corpus -- the selection
    `bench/locator-rust/coreb_gate.py` used for every banked CoREB number."""
    pyarrow = pytest.importorskip("pyarrow.parquet")
    release = ROOT / "bench" / "coreb" / "release_v2603"
    corpus = release / "code_corpus-release_v2603-00000-of-00001.parquet"
    queries = release / "text2code_queries-release_v2603-00000-of-00001.parquet"
    qrels = release / "text2code_qrels-release_v2603-00000-of-00001.parquet"
    for path in (corpus, queries, qrels):
        if not path.is_file():
            # `raise pytest.skip.Exception`: ty cannot type `pytest.skip(...)`,
            # and the repo's other parity tests use this form for the same reason.
            raise pytest.skip.Exception(f"missing {path.relative_to(ROOT)}")
    docs = {r["code_id"] for r in pyarrow.read_table(corpus).to_pylist()}
    rel: dict[str, set[str]] = {}
    for row in pyarrow.read_table(qrels).to_pylist():
        rel.setdefault(row["query_id"], set()).add(row["doc_id"])
    picked = [
        q
        for q in pyarrow.read_table(queries).to_pylist()
        if q["language_constraint"] == "none"
        and any(d in docs for d in rel.get(q["query_id"], ()))
    ]
    return [q["query"] for q in picked[:limit]]


def test_probe_routes_13_identifier_37_nl() -> None:
    queries = _probe_queries()
    routed = tuple(q for q in queries if identifierish(q))
    assert routed == PROBE_IDENTIFIER
    assert (len(routed), len(queries) - len(routed)) == (13, 37)


def test_coreb_picked_set_routes_120_nl() -> None:
    queries = _coreb_picked()
    assert len(queries) == 120
    ident = [q for q in queries if identifierish(q)]
    assert ident == [], f"{len(ident)} CoREB queries routed identifier-ish"


@pytest.mark.parametrize("query", IDENTIFIER_CONTROLS)
def test_identifier_controls(query: str) -> None:
    assert identifierish(query) is True


@pytest.mark.parametrize("query", NL_CONTROLS)
def test_nl_controls(query: str) -> None:
    assert identifierish(query) is False


def test_a_long_query_is_natural_language_whatever_it_contains() -> None:
    # The 2026-11-20 bug: a capitalised sentence with a sentence period and an
    # inline identifier routed identifier-ish, so the NL leg was unreachable.
    sentence = "Given the rows in store.py, how is the EGR2 header validated"
    assert len(sentence.split()) > 6
    assert identifierish(sentence) is False


def test_sentence_period_is_not_a_separator() -> None:
    # `file.` and `step 2. run` have nothing after the dot; a leading dot has
    # no name before it.
    assert identifierish("Where is the config file.") is False
    # `step 2. run` carries a digit but three words, and its dot has nothing
    # after it inside the token: NL on both counts.
    assert identifierish("step 2. run") is False
    assert identifierish(".gitignore") is False


def test_interior_dot_rules() -> None:
    assert interior_dot("registry.example.com") is True
    assert interior_dot("0..10") is True
    assert interior_dot("e.g. this") is False
    assert interior_dot("Where is the config file.") is False
    assert interior_dot("..") is False
    assert identifierish("registry.example.com") is True
    assert identifierish("html.parser") is True


def test_acronym_branch_is_load_bearing() -> None:
    """`EGR2 calibration scales` routes identifier ONLY via `interior_cap`.

    Measured (2026-11-23, `probe/corpus`, k=25): depth 15/quota 10 and 25/quota
    10 both return `store.rs` at rank 1; 25/0 and 40/0 do not return it at all.
    The NL route sets quota 0, so deleting the acronym branch turns a rank-1
    answer into a miss. The lowercased control proves the branch is the clause
    that decides it -- nothing else in the predicate holds this query.
    """
    assert identifierish("EGR2 calibration scales") is True
    assert identifierish("egr2 calibration scales") is False


def test_screaming_is_bounded_in_chars_not_bytes() -> None:
    # The Rust original compared `t.len()`, which is UTF-8 BYTES, so the same
    # query got a different verdict depending on its alphabet. Five multibyte
    # capitals plus 30 ASCII digits is 45 bytes but 40 CHARS: the char bound
    # says identifier, the byte bound says NL. Reaching the clause at all needs
    # single-char words (any word with a second capital is `interior_cap`).
    body = "É É É É É " + "0" * 30
    assert (len(body), len(body.encode())) == (40, 45)
    assert identifierish(body) is True
    assert identifierish(body + "0") is False  # 41 chars, past the bound


def test_deep_threshold_is_twice_the_cap_the_deep_route_selects() -> None:
    nl = NL_CONTROLS[1]
    shallow = plan_with(nl, n_chunks=79)
    assert (shallow.ident, shallow.deep) == (False, False)
    assert (shallow.static_depth, shallow.union_cap, shallow.bm25_quota) == (
        DEPTH_NL,
        UNION_CAP,
        QUOTA_NL,
    )
    deep = plan_with(nl, n_chunks=80)
    assert (deep.ident, deep.deep) == (False, True)
    assert (deep.static_depth, deep.union_cap, deep.bm25_quota) == (
        DEPTH_NL_LARGE,
        UNION_CAP_NL_LARGE,
        QUOTA_NL,
    )


def test_explicit_union_cap_moves_the_deep_threshold_with_it() -> None:
    nl = NL_CONTROLS[1]
    ov = Overrides(union_cap=30)
    assert plan_with(nl, overrides=ov, n_chunks=59).static_depth == DEPTH_NL
    moved = plan_with(nl, overrides=ov, n_chunks=60)
    assert moved.deep is True
    assert (moved.static_depth, moved.union_cap) == (DEPTH_NL_LARGE, 30)


def test_identifier_route_ignores_the_deep_threshold() -> None:
    # A large corpus does not deepen an identifier query: the identifier depth
    # is the measured "answer inside 15 in every identifier case".
    plan = plan_with("getUserById", n_chunks=10_000)
    assert plan.deep is False
    assert (plan.static_depth, plan.bm25_quota, plan.union_cap) == (
        DEPTH_IDENT,
        QUOTA_IDENT,
        UNION_CAP,
    )


def test_nl_deep_enough_is_two_times_the_cap() -> None:
    assert nl_deep_enough(79, 40) is False
    assert nl_deep_enough(80, 40) is True
    assert nl_deep_enough(56, 28) is True


def test_overrides_win_for_both_shapes_and_fast_skips_the_judge() -> None:
    ov = Overrides(static_depth=7, bm25_quota=3, union_cap=11)
    for query in ("getUserById", NL_CONTROLS[1]):
        plan = plan_with(query, overrides=ov, n_chunks=500)
        assert (plan.static_depth, plan.bm25_quota, plan.union_cap) == (7, 3, 11)
    fast = plan_with(NL_CONTROLS[1], fast=True, n_chunks=4)
    assert fast.rerank is False


def test_bm25_quota_zero_is_an_override_not_an_absence() -> None:
    # `0` disables the leg and is falsy: a plan builder that used `or` would
    # silently restore QUOTA_IDENT here.
    plan = plan_with("getUserById", overrides=Overrides(bm25_quota=0), n_chunks=10)
    assert plan.bm25_quota == 0
