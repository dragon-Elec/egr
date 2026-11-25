"""Rendered-hit parity: replay oracle JSON, compare human text byte for byte.

The oracle run (``egr quick --fast`` on a 3-file scratch tree) is committed as
JSON + its human rendering. Re-running the pipeline is not needed: the hit
renderer is a pure function of the JSON document, and that is exactly the seam
the Rust and Python front ends share. This is deliberate — the alternative is
a model load per test.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pyegr import errors, render

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> dict[str, object]:
    return json.loads((FIXTURES / name).read_text())


def text(name: str) -> str:
    return (FIXTURES / name).read_text()


# ---------------------------------------------------------------------------
# search: paths / snippet / full
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("detail", ["paths", "snippet", "full"])
def test_search_human_render_is_byte_identical(detail: str) -> None:
    doc = load(f"search_{detail}.json")
    assert render.render_search_human(doc, detail) == text(f"search_{detail}.txt")


@pytest.mark.parametrize("detail", ["paths", "snippet", "full"])
def test_quick_human_render_is_byte_identical(detail: str) -> None:
    doc = load(f"quick_{detail}.json")
    assert render.render_quick_human(doc, detail) == text(f"quick_{detail}.txt")


def test_quick_term_locator_uses_the_locator_tag() -> None:
    doc = load("quick_term_snippet.json")
    assert render.render_quick_human(doc, "snippet") == text("quick_term_snippet.txt")
    hit = render.parse_hits(doc)[0]
    assert hit.match is not None
    assert hit.match.locator == "term"
    assert hit.match.synthetic is False
    assert render.locator_tag(hit.match) == ">"
    # A preview is the other state, and prints the tilde.
    preview = render.parse_hits(doc)[1]
    assert preview.match is not None
    assert preview.match.locator == "preview"
    assert preview.match.synthetic is True
    assert render.locator_tag(preview.match) == "~"


def test_line_is_the_chunk_start_while_match_line_is_located() -> None:
    # The hit that motivated the documented distinction: the chunk starts at
    # line 1, the term sits on line 3, and the snippet must use 3.
    hit = render.parse_hits(load("search_snippet.json"))[0]
    assert hit.line == 1
    assert hit.line_end == 4
    assert hit.located_line == 3
    assert hit.chunk_start == 1
    rendered = render.render_search_human(load("search_snippet.json"), "snippet")
    assert "> 3: alpha beta gamma second line the needle is here" in rendered
    assert "match.line" in render.LINE_NOTE


def test_quote_is_verbatim_and_preview_has_none() -> None:
    hits = render.parse_hits(load("search_snippet.json"))
    term = hits[0]
    assert term.match is not None
    assert term.match.quote == "the needle is here"
    assert term.match.quote_truncated is False
    assert render.quoted_source_line(term) == "the needle is here"
    # `text` is a rendering of the line, not a quote: here they coincide, but
    # the preview hit proves the discriminator (no honest line -> null).
    preview = hits[1]
    assert preview.match is not None
    assert preview.match.locator == "preview"
    assert preview.match.quote is None
    assert render.quoted_source_line(preview) is None


def test_stale_key_travels_on_search_hits_and_only_nonfresh_is_printed() -> None:
    doc = load("search_paths.json")
    doc["results"][0]["stale"] = "changed"  # type: ignore[index]
    rendered = render.render_search_human(doc, "paths")
    assert "    stale: changed\n" in rendered
    # fresh hits print no stale line at all.
    assert rendered.count("stale:") == 1


def test_detail_ladder_shape() -> None:
    paths = render.parse_hits(load("search_paths.json"))
    snippet = render.parse_hits(load("search_snippet.json"))
    full = render.parse_hits(load("search_full.json"))
    assert all(hit.match is None and hit.body is None for hit in paths)
    assert all(hit.match is not None and hit.body is None for hit in snippet)
    assert all(hit.body is not None for hit in full)


def test_no_results_renders_the_documented_line() -> None:
    assert render.render_search_human({"results": []}, "paths") == "no results\n"
    assert render.render_quick_human({"results": []}, "paths") == "no results\n"


# ---------------------------------------------------------------------------
# refusals: never invent a line, never let the two flags disagree
# ---------------------------------------------------------------------------


def test_synthetic_contradicting_locator_is_refused() -> None:
    raw = json.loads((FIXTURES / "quick_snippet.json").read_text())
    raw["results"][0]["match"]["locator"] = "preview"
    raw["results"][0]["match"]["synthetic"] = False
    with pytest.raises(errors.RenderError):
        render.parse_hits(raw)


def test_preview_with_a_quote_is_refused() -> None:
    raw = json.loads((FIXTURES / "quick_snippet.json").read_text())
    # results[1] is the preview (results[0] is the term hit).
    assert raw["results"][1]["match"]["locator"] == "preview"
    raw["results"][1]["match"]["quote"] = "a line it never found"
    with pytest.raises(errors.RenderError):
        render.parse_hits(raw)


def test_bad_detail_is_a_usage_error() -> None:
    with pytest.raises(errors.InvalidValueError) as caught:
        render.parse_detail("zzz")
    assert caught.value.exit_code == 2
    assert caught.value.message == "--detail must be paths, snippet or full (got 'zzz')"


def test_missing_match_at_snippet_does_not_invent_one() -> None:
    doc = load("search_paths.json")
    with pytest.raises(errors.RenderError):
        render.render_search_human(doc, "snippet")


def test_rust_lines_matches_str_lines_semantics() -> None:
    assert render.rust_lines("") == []
    assert render.rust_lines("a\nb\n") == ["a", "b"]
    assert render.rust_lines("a\r\nb") == ["a", "b"]
    # Python's splitlines would split on \v; str::lines does not.
    assert render.rust_lines("a\vb") == ["a\vb"]
