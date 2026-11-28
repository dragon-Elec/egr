"""`EGR_CONTEXT` / `EGR_CONTEXT_LEGS`: the builder, the plan, and the split.

Moved here from `tests/test_quick_assemble.py` when the builder left
`pyegr/quick.py` for its own module; the assembly layer still re-exports every
name, and one test below pins that so a caller importing from there keeps
working.
"""

from __future__ import annotations

import pytest

from pyegr.context_text import (
    ContextPlan,
    context_legs,
    context_mode,
    context_plan,
    context_text,
    leg_texts,
)
from pyegr.errors import CommandError
from pyegr.quick import context_text as quick_context_text


def test_quick_reexports_the_builder() -> None:
    assert quick_context_text is context_text


# ---- EGR_CONTEXT: the text ------------------------------------------------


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
    with pytest.raises(CommandError):
        context_mode()
    monkeypatch.setenv("EGR_CONTEXT", "path")
    assert context_mode() == "path"


# ---- EGR_CONTEXT_LEGS: which legs ----------------------------------------


def test_legs_unset_is_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGR_CONTEXT_LEGS", raising=False)
    assert context_legs() == "all"


def test_legs_bad_value_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_CONTEXT_LEGS", "static+judge")
    with pytest.raises(CommandError):
        context_legs()


@pytest.mark.parametrize(
    ("legs", "expected"),
    [
        ("all", {"static", "fts", "judge"}),
        ("static", {"static"}),
        ("fts", {"fts"}),
        ("static+fts", {"static", "fts"}),
        ("judge", {"judge"}),
    ],
)
def test_plan_enables_exactly_the_named_legs(legs: str, expected: set[str]) -> None:
    plan = ContextPlan(mode="path", legs=legs)
    got = {leg for leg in ("static", "fts", "judge") if plan.enabled(leg)}
    assert got == expected


def test_plan_text_is_per_leg() -> None:
    plan = ContextPlan(mode="path", legs="static+fts")
    body, path, root = "body", "/r/lib/retry.rs", "/r"
    assert plan.text("static", body, path, root) == "lib/retry.rs\nbody"
    assert plan.text("fts", body, path, root) == "lib/retry.rs\nbody"
    assert plan.text("judge", body, path, root) == body


def test_plan_with_mode_off_is_the_identity_on_every_leg() -> None:
    plan = ContextPlan(mode="off", legs="all")
    for leg in ("static", "fts", "judge"):
        assert plan.text(leg, "body", "/r/lib/retry.rs", "/r") == "body"
        assert not plan.enabled(leg)


def test_context_plan_reads_both_knobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_CONTEXT", "path+title")
    monkeypatch.setenv("EGR_CONTEXT_LEGS", "judge")
    assert context_plan() == ContextPlan(mode="path+title", legs="judge")


class _Chunk:
    __slots__ = ("body", "path", "breadcrumb")

    def __init__(self, body: str, path: str, breadcrumb: tuple[str, ...] = ()) -> None:
        self.body = body
        self.path = path
        self.breadcrumb = breadcrumb


CHUNKS = [_Chunk("alpha", "/r/lib/retry.rs"), _Chunk("beta", "/r/src/app.rs")]


def test_leg_texts_share_one_list_when_both_retrieval_legs_agree() -> None:
    for legs in ("all", "static+fts", "judge"):
        plan = ContextPlan(mode="path", legs=legs)
        static, fts = leg_texts(plan, CHUNKS, "/r")
        assert static is fts, legs


def test_leg_texts_differ_only_when_the_two_retrieval_legs_disagree() -> None:
    static, fts = leg_texts(ContextPlan(mode="path", legs="static"), CHUNKS, "/r")
    assert static[0] == "lib/retry.rs\nalpha"
    assert fts[0] == "alpha"
    assert static is not fts
    static, fts = leg_texts(ContextPlan(mode="path", legs="fts"), CHUNKS, "/r")
    assert static[0] == "alpha"
    assert fts[0] == "lib/retry.rs\nalpha"


def test_leg_texts_judge_only_leaves_both_retrieval_legs_raw() -> None:
    plan = ContextPlan(mode="path+title", legs="judge")
    static, fts = leg_texts(plan, CHUNKS, "/r")
    assert static == ["alpha", "beta"]
    assert fts is static



def test_header_sits_between_the_context_lines_and_the_body() -> None:
    plan = ContextPlan(mode="path+title", legs="all")
    static, _ = leg_texts(
        plan, CHUNKS, "/r", ["class A:\n    def b():", ""], cap=None
    )
    assert static[0] == "lib/retry.rs\nretry\nclass A:\n    def b():\nalpha"
    assert static[1] == "src/app.rs\napp\nbeta"


def test_header_applies_even_when_context_is_off() -> None:
    static, fts = leg_texts(
        ContextPlan(mode="off", legs="all"), CHUNKS, "/r", ["class A:", ""]
    )
    assert static[0] == "class A:\nalpha"
    assert fts is static


def test_header_spends_the_chunk_cap_and_clips_the_body() -> None:
    body = "x" * 100
    chunks = [_Chunk(body, "/r/a.py")]
    static, _ = leg_texts(
        ContextPlan(mode="off", legs="all"), chunks, "/r", ["h" * 40], cap=100
    )
    assert len(static[0]) == 100
    assert static[0].startswith("h" * 40 + "\n")
    assert static[0].endswith("xxx")


def test_a_header_that_cannot_fit_is_dropped_not_the_body() -> None:
    body = "y" * 90
    chunks = [_Chunk(body, "/r/a.py")]
    static, _ = leg_texts(
        ContextPlan(mode="off", legs="all"), chunks, "/r", ["h" * 200], cap=100
    )
    assert static[0] == body
