"""Snippet parity: ``quote`` / ``locator`` / ``quote_truncated`` byte for byte.

The committed fixtures are two oracle runs per query on one scratch tree:
``--detail snippet`` for the ``match`` object and ``--detail full`` for the body
it was derived from, joined by chunk. Recomputing from the body is the same seam
the Rust and Python front ends share, so the check needs no model and no index.

Also asserted, because it is the point of ``quote``: the quoted line is the
file's own line at ``match.line``, not the chunk start and not the rendered
window.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from pyegr.render import rust_lines
from pyegr.search import fts_tokens
from pyegr.snippet import (
    QUOTE_MAX,
    SNIPPET_MAX,
    Locator,
    MatchSnippet,
    find_ci,
    quote_of_line,
    snippet_for,
)

if TYPE_CHECKING:
    from tests.conftest import StubIndexCache

FIXTURES = Path(__file__).parent / "fixtures"
TREE = FIXTURES / "snippet_tree"


def fixture(family: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"snippet_{family}.json").read_text())


def blocks(family: str) -> list[dict[str, Any]]:
    return list(fixture(family)["queries"])  # type: ignore[arg-type]


def flat(family: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(block["query"]), hit)
        for block in blocks(family)
        for hit in block["results"]  # type: ignore[index]
    ]


def as_dict(match: MatchSnippet) -> dict[str, Any]:
    return {
        "line": match.line,
        "text": match.text,
        "synthetic": match.synthetic,
        "locator": str(match.locator),
        "quote": match.quote,
        "quote_truncated": match.quote_truncated,
    }


# ---------------------------------------------------------------------------
# golden parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family,allow_occurrence", [("search", False), ("quick", True)])
def test_every_recorded_match_is_byte_identical(family: str, allow_occurrence: bool) -> None:
    pairs = flat(family)
    assert len(pairs) >= 10, "the gate needs at least ten real hits per command"
    for query, hit in pairs:
        got = snippet_for(
            str(hit["body"]),
            int(hit["line"]),
            fts_tokens(query),
            leg_lexical=bool(hit["leg_lexical"]),
            allow_occurrence=allow_occurrence,
        )
        assert as_dict(got) == hit["match"], f"{family} {query!r} {hit['path']}"


@pytest.mark.parametrize("family,allow_occurrence", [("search", False), ("quick", True)])
def test_quote_is_the_files_line_at_match_line(family: str, allow_occurrence: bool) -> None:
    checked = 0
    for _query, hit in flat(family):
        match = hit["match"]
        if match["quote"] is None:
            continue
        body_line = rust_lines(str(hit["body"]))[int(match["line"]) - int(hit["line"])]
        assert match["quote"] == body_line[:QUOTE_MAX], "quote is the BODY's line"
        text = (TREE / str(hit["path"])).read_bytes().decode()
        source = rust_lines(text)[int(match["line"]) - 1]
        # No fixture chunk is a split piece, so the body line and the file line
        # must be the same characters; a split-line hit would be a different
        # claim (see test_a_long_line_split_by_the_chunker_quotes_its_piece).
        assert body_line == source
        assert match["quote"] == source[:QUOTE_MAX], f"{hit['path']}:{match['line']}"
        assert match["quote_truncated"] is (len(source) > QUOTE_MAX)
        assert int(hit["line"]) <= int(match["line"]) <= int(hit["line_end"])
        checked += 1
    assert checked >= 10, "at least ten quotes must be checked against live file lines"


def test_locator_states_are_actually_exercised() -> None:
    search_locators = {str(hit["match"]["locator"]) for _q, hit in flat("search")}
    quick_locators = {str(hit["match"]["locator"]) for _q, hit in flat("quick")}
    assert search_locators == {"term", "preview"}, "search never claims `occurrence`"
    assert quick_locators == {"term", "occurrence", "preview"}


def test_quote_is_null_exactly_when_the_locator_is_preview() -> None:
    for family in ("search", "quick"):
        for _query, hit in flat(family):
            match = hit["match"]
            assert (match["quote"] is None) is (match["locator"] == "preview")


def test_truncation_is_reported_not_drawn() -> None:
    truncated = [hit for _q, hit in flat("search") if hit["match"]["quote_truncated"]]
    assert truncated, "the fixture must include a capped quote"
    for hit in truncated:
        quote = hit["match"]["quote"]
        assert quote is not None
        assert len(quote) == QUOTE_MAX
        assert not quote.endswith("…"), "a truncated quote is a PREFIX, never elided"


# ---------------------------------------------------------------------------
# constructors and the rules behind them
# ---------------------------------------------------------------------------


def test_term_snippet_centres_on_the_token() -> None:
    body = "filler " * 100 + "execution provider lives here"
    match = snippet_for(body, 41, ["provider"], leg_lexical=True)
    assert match.locator is Locator.TERM
    assert not match.synthetic
    assert "provider" in match.text
    assert len(match.text) <= SNIPPET_MAX + 1
    assert match.line == 41


def test_line_is_absolute_not_chunk_relative() -> None:
    body = "line one\nline two\nneedle here\nline four"
    match = snippet_for(body, 41, ["needle"], leg_lexical=True)
    assert match.line == 43


def test_quote_is_verbatim_while_text_is_a_rendering() -> None:
    body = "line one\nline two\nneedle here\nline four"
    match = snippet_for(body, 41, ["needle"], leg_lexical=True)
    assert match.quote == "needle here"
    assert not match.quote_truncated
    long_line = "prefix " + "x" * 300 + " suffix"
    match = snippet_for(f"intro\n{long_line}\noutro", 1, ["prefix"], leg_lexical=True)
    assert match.line == 2
    assert match.quote is not None and len(match.quote) == QUOTE_MAX
    assert match.quote_truncated
    assert not match.quote.endswith("…")


def test_quote_truncation_lands_on_a_char_boundary() -> None:
    line = "needle " + "世" * 400
    match = snippet_for(f"intro\n{line}\nafter", 1, ["needle"], leg_lexical=True)
    assert match.line == 2
    assert match.quote is not None
    assert len(match.quote) == QUOTE_MAX
    assert match.quote == line[:QUOTE_MAX]
    assert match.quote_truncated is True


def test_preview_has_no_quote_and_uses_the_first_non_blank_line() -> None:
    match = snippet_for("\n\n\nactual content here", 10, ["absent"], leg_lexical=True)
    assert match.locator is Locator.PREVIEW
    assert match.synthetic
    assert match.line == 10, "preview line is the chunk start"
    assert match.text == "actual content here"
    assert match.quote is None
    assert not match.quote_truncated


def test_preview_text_is_capped_at_160_chars_plus_an_ellipsis() -> None:
    match = snippet_for("x" * 300, 1, [], leg_lexical=False)
    assert len(match.text) == SNIPPET_MAX + 1
    assert match.text.endswith("…")


def test_occurrence_needs_a_token_and_degrades_to_preview() -> None:
    body = "one\ntwo\nneedle here\nfour"
    hit = snippet_for(body, 1, ["needle"], leg_lexical=False, allow_occurrence=True)
    assert hit.locator is Locator.OCCURRENCE
    assert hit.line == 3
    assert hit.quote == "needle here"
    miss = snippet_for(body, 1, ["absent"], leg_lexical=False, allow_occurrence=True)
    assert miss.locator is Locator.PREVIEW


def test_search_never_claims_occurrence() -> None:
    body = "one\ntwo\nneedle here\nfour"
    match = snippet_for(body, 1, ["needle"], leg_lexical=False)
    assert match.locator is Locator.PREVIEW


def test_a_long_line_split_by_the_chunker_quotes_its_piece() -> None:
    """A chunker piece is not the whole file line; `quote` is honest about it.

    Rust snippet.rs names this case: `line` is the line number the existing
    field already used, and the quote is the piece's first 200 chars with
    `quote_truncated` true. Do not re-derive the file line here — the point is
    that the body is the authority for what was quoted.
    """
    piece = "needle " + "y" * 3000
    match = snippet_for(piece, 7, ["needle"], leg_lexical=True)
    assert match.line == 7
    assert match.quote == piece[:QUOTE_MAX]
    assert match.quote_truncated is True


def test_quote_of_line_outside_the_body_is_null() -> None:
    assert quote_of_line("only\ntwo lines", 1, 9) is None


def test_quote_of_line_reports_an_inconsistency_on_stderr() -> None:
    import io

    err = io.StringIO()
    assert quote_of_line("a\nb", 1, 5, err=err) is None
    assert "outside chunk" in err.getvalue()


def test_find_ci_returns_a_byte_offset() -> None:
    assert find_ci("abc", "") is None
    assert find_ci("", "a") is None
    assert find_ci("Hello World", "world") == 6
    # Byte offset, not char index: three two-byte chars precede the match.
    hay = "éééneedle"
    assert find_ci(hay, "NEEDLE") == len("ééé".encode())


def test_longest_token_wins_at_the_same_offset() -> None:
    body = "use getUserById here"
    match = snippet_for(body, 1, ["get", "getUserById"], leg_lexical=True)
    assert match.line == 1
    assert match.quote == body
    # Both tokens start at byte 4; the longer one is the more specific claim and
    # only affects which token decided, not the line.
    assert match.text.startswith("use getUserById")


def test_empty_tokens_fall_back_to_preview() -> None:
    match = snippet_for("body text", 7, ["", "   "], leg_lexical=True)
    assert match.locator is Locator.PREVIEW


# ---------------------------------------------------------------------------
# live parity against the oracle
# ---------------------------------------------------------------------------


def test_live_search_matches_the_oracle(
    tmp_path: Path, stub_index: StubIndexCache
) -> None:
    import os
    import subprocess

    binary = os.environ.get("EGR_BIN")
    if not binary:
        raise pytest.skip.Exception("set EGR_BIN to the oracle binary for the live half")
    source = tmp_path / "source"
    source.mkdir()
    for rel, body in (
        ("alpha.txt", "intro\nneedle on line two\n" + "x" * 250 + " needle tail\n"),
        ("beta.txt", "no target token here\njust prose\n"),
    ):
        (source / rel).write_bytes(body.encode())
    # Oracle-built, from the session cache: this test only reads the index.
    tree = stub_index.copy(source, tmp_path / "tree", builder="oracle")

    def run(detail: str) -> dict[str, Any]:
        done = subprocess.run(
            [binary, "search", "needle", "--embedder", "stub", "--detail", detail,
             "--k", "10", "--json"],
            cwd=tree, capture_output=True, text=True, timeout=120,
        )
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    snippet = run("snippet")
    full = run("full")
    bodies = {(hit["path"], hit["line"]): hit["body"] for hit in full["results"]}
    for hit in snippet["results"]:
        body = bodies[(hit["path"], hit["line"])]
        mine = snippet_for(
            body,
            hit["line"],
            fts_tokens("needle"),
            leg_lexical=hit["legs"]["lexical"] is not None,
        )
        assert as_dict(mine) == hit["match"]
        if mine.quote is not None:
            text = Path(hit["path"]).read_bytes().decode()
            assert mine.quote == rust_lines(text)[mine.line - 1][:QUOTE_MAX]
