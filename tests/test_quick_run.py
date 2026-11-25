"""Unit tests for the `quick` driver's model-independent seams.

The end-to-end gate is the probe corpus (`bench/quick-wire/probe_gate.py`),
which needs a daemon. These tests run with no model and no socket: they pin the
pieces whose drift is silent — the union order the judge is handed, the f32
arithmetic, the refusal prefix, and the daemon-free failure shapes.
"""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pyegr import errors, quick_run
from pyegr.budget import BudgetExceeded, MaxBytesExceeded
from pyegr.quick import (
    MODE_STATIC_ONLY,
    QuickChunk,
    QuickTimings,
    Rerank,
    assemble,
)
from pyegr.route import Overrides, plan_with


def _chunks(count: int) -> list[QuickChunk]:
    return [
        QuickChunk(path=f"/t/f{i}.rs", line=1, line_end=1, body=f"body {i}")
        for i in range(count)
    ]


def test_union_order_is_the_order_assemble_uses() -> None:
    """`_union_order` and `assemble` must not disagree about the candidate set.

    The driver needs the union BEFORE `assemble` runs (the judge scores it), so
    the loop exists in two places; this is the pin.
    """
    chunks = _chunks(6)
    static_hits = [(4, 0.9), (1, 0.8), (5, 0.7), (2, 0.6)]
    bm25_hits = [(2, 9.0), (6, 8.0), (3, 7.0)]
    plan = plan_with("q", fast=True, overrides=Overrides(union_cap=5), n_chunks=6)
    expected = quick_run._union_order(static_hits, bm25_hits, plan.union_cap)
    outcome = assemble(
        chunks=chunks,
        static_hits=static_hits,
        bm25_hits=bm25_hits,
        plan=plan,
        fts_q='"q"*',
        k=6,
        est_chunks=6.0,
        per_file=0,  # no drops, so the output order IS the union order
        rerank=Rerank(mode=MODE_STATIC_ONLY),
        timings=QuickTimings(),
    )
    got = [outcome.results[i].path for i in range(len(outcome.results))]
    want = [chunks[i].path for i in expected]
    assert got == want
    # static first and uncapped, BM25 only while the union is short
    assert expected[:4] == [3, 0, 4, 1]
    assert expected[4:] == [5]  # id 2 already seen, id 3 fresh but union full


def test_union_order_truncates_at_the_cap() -> None:
    chunks = _chunks(4)
    del chunks
    order = quick_run._union_order([(1, 1.0), (2, 0.9), (3, 0.8)], [], 2)
    assert order == [0, 1]


def test_dot_is_sequential_f32() -> None:
    a = np.array([0.1, 0.2, 0.3, -0.4], dtype=np.float32)
    b = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32)
    acc = np.float32(0.0)
    for x, y in zip(a, b):
        acc = np.float32(acc + np.float32(x) * np.float32(y))
    assert quick_run._dot(a, b) == float(acc)


def test_normalize_is_unit_length_and_zero_safe() -> None:
    v = np.array([3.0, 4.0], dtype=np.float32)
    unit = quick_run._normalize(v)
    assert np.float32(np.linalg.norm(unit)) == pytest.approx(1.0)
    zeros = np.zeros(4, dtype=np.float32)
    assert np.array_equal(quick_run._normalize(zeros), zeros)


def test_refusal_gets_the_quick_context_prefix() -> None:
    exc = quick_run._refused(BudgetExceeded("budget exceeded: boom"))
    assert isinstance(exc, errors.CommandError)
    assert exc.message == "quick failed: budget exceeded: boom"
    assert exc.hint.startswith("narrow <path>")
    maxb = quick_run._refused(MaxBytesExceeded("too much"))
    assert maxb.message.startswith("quick failed: ")
    assert "--max-bytes if you have the memory" in maxb.hint


def test_hs1_identity_is_absent_without_artifacts(tmp_path: Path) -> None:
    assert quick_run._hs1_model_id(tmp_path) is None
    stage = tmp_path / "models" / "hs-rerank-1"
    assert quick_run._hs1_missing(tmp_path) == [
        str(stage / "model.onnx"),
        str(stage / "model.onnx.data"),
        str(stage / "tokenizer.json"),
    ]


def test_rank_by_is_stable_on_ties() -> None:
    order = [3, 1, 2]
    assert quick_run._rank_by(order, [1.0, 1.0, 0.0]) == [3, 1, 2]
    assert quick_run._rank_by(order, [0.0, 2.0, 1.0]) == [1, 2, 3]


def _opts(target: Path) -> quick_run.RunOptions:
    return quick_run.RunOptions(
        query="q",
        target=target,
        k=5,
        detail="paths",
        per_file=1,
        fast=True,
        slice_words=110,
        static_depth=None,
        bm25_quota=None,
        union_cap=None,
        judge="hs1",
        judge_explicit=False,
        locator="off",
        no_ignore=True,
        budget_seconds=10.0,
        max_bytes=64 * 1024 * 1024,
        embedder=None,
        quiet=True,
    )


def test_over_budget_tree_refuses_before_any_daemon(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello world\n" * 200)
    with pytest.raises(errors.CommandError) as excinfo:
        quick_run.run(
            replace(_opts(tmp_path), budget_seconds=0.0001), err=io.StringIO()
        )
    assert excinfo.value.message.startswith("quick failed: budget exceeded:")
    assert "narrow <path>" in excinfo.value.hint


def test_locator_arm_is_a_named_unsupported_failure(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello\n")
    with pytest.raises(errors.UnsupportedError) as excinfo:
        quick_run.run(
            replace(_opts(tmp_path), locator="pick"), err=io.StringIO()
        )
    assert "--locator pick" in excinfo.value.message


def test_cli_empty_query_matches_the_oracle_envelope() -> None:
    """Empty query is exit 1, one JSON object, quick-prefixed (oracle 0.9.1)."""
    from pyegr.cli import main

    stdout, stderr = io.StringIO(), io.StringIO()
    rc = main(["quick", "", ".", "--json"], stdout=stdout, stderr=stderr)
    assert rc == 1
    obj = json.loads(stdout.getvalue())
    assert obj["error"]["message"] == "quick failed: empty query — provide search terms"
    assert obj["error"]["hint"] == "pass real search terms"
    assert stderr.getvalue() == ""


def test_cli_missing_path_is_the_oracle_message() -> None:
    from pyegr.cli import main

    stdout, stderr = io.StringIO(), io.StringIO()
    rc = main(["quick", "abc", "/nope/nope", "--json"], stdout=stdout, stderr=stderr)
    assert rc == 1
    obj = json.loads(stdout.getvalue())
    assert obj["error"]["message"] == (
        "path not accessible: /nope/nope — check the path exists and is readable"
    )
