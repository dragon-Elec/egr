"""Tests for the wire-format boundary: the trailing-brace repair, ``rrf``
absence, and error-envelope fidelity.

These are the guards that keep the shim honest. The repair is a documented
workaround for a real binary defect and must stay narrow; the ``rrf`` absence
is a regression guard against someone later forwarding the whole envelope.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from egr_mcp.client import (
    EgrBinaryMissingError,
    EgrClient,
    EgrCommandError,
    EgrJsonError,
    _repair_trailing_brace,
    resolve_binary,
    shape_quick_results,
    shape_search_results,
)

try:
    BIN = str(resolve_binary())
except EgrBinaryMissingError:  # pragma: no cover - environment guard
    BIN = None


# ----------------------------------------------------------------------
# The trailing-brace repair (known binary defect)
# ----------------------------------------------------------------------


class TestTrailingBraceRepair:
    def test_repairs_exactly_one_surplus_brace(self) -> None:
        good = '{"root":"/x","indexed":true,"daemon":{"running":true}}'
        repaired = _repair_trailing_brace(good + "}")
        assert repaired == json.loads(good)

    def test_leaves_valid_json_alone_by_refusing(self) -> None:
        """Valid JSON never reaches the repair; if it did, removing a brace
        would corrupt it, so the helper must decline."""
        assert _repair_trailing_brace('{"a":1}') is None

    def test_declines_other_corruption(self) -> None:
        for text in (
            '{"a":1',
            '{"a":1} trailing',
            'not json }}',
            '{"a":1}}}',  # two surplus braces: ambiguous, do not guess
            "",
        ):
            assert _repair_trailing_brace(text) is None, text

    def test_declines_non_object(self) -> None:
        assert _repair_trailing_brace("[1,2]}") is None

    def test_live_status_parses_despite_defect(self) -> None:
        """End-to-end: `status` on a real root must not raise even though the
        binary appends a brace when a daemon is running."""
        if BIN is None:
            pytest.skip("egr binary not found")
        client = EgrClient(root=Path("/tmp/opencode"))
        out = client.status()
        assert "indexed" in out
        assert "daemon" in out


# ----------------------------------------------------------------------
# rrf absence — the boundary contract
# ----------------------------------------------------------------------


class TestRrfAbsent:
    def test_search_shaping_drops_rrf(self) -> None:
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {"rank": 1, "path": "/a", "line": 1, "line_end": 1,
                 "legs": {"vector": 1, "lexical": 1}, "cosine": 0.5,
                 "bm25": 1.0, "rrf": 0.032787, "score": 1.0}
            ],
        }
        shaped = shape_search_results(raw, 1, "paths")
        assert "rrf" not in shaped["results"][0]
        assert "score" not in shaped["results"][0]

    def test_quick_shaping_drops_rrf(self) -> None:
        raw = {
            "query": "q",
            "k": 1,
            "results": [
                {"rank": 1, "path": "/a", "line": 1, "line_end": 1,
                 "legs": {"vector": 1, "lexical": None}, "cosine": -1.0,
                 "cosine_source": "rerank", "bm25": None, "rrf": 0.016393}
            ],
        }
        shaped = shape_quick_results(raw, 1, "paths")
        assert "rrf" not in shaped["results"][0]

    def test_rrf_absent_from_every_top_level_too(self) -> None:
        """A future 'forward the envelope' change would leak it at the top."""
        raw = {"query": "q", "k": 1, "rrf": 0.9, "results": []}
        for shaper in (shape_search_results, shape_quick_results):
            shaped = shaper(raw, 1, "paths")
            assert "rrf" not in shaped


# ----------------------------------------------------------------------
# Error envelope fidelity
# ----------------------------------------------------------------------


class TestErrorEnvelope:
    def test_command_error_keeps_message_and_hint(self, tmp_path: Path) -> None:
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrCommandError) as excinfo:
            client.search(query="anything")
        err = excinfo.value
        assert err.egr_message
        assert err.hint
        assert "fix:" in err.message, "the hint must survive into the message"

    def test_json_error_names_stdout(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        stub = tmp_path / "egr-junk"
        stub.write_text('#!/bin/sh\necho "definitely not json"\nexit 0\n')
        stub.chmod(0o755)
        monkeypatch.setenv("EGR_BIN", str(stub))
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrJsonError) as excinfo:
            client.run_egr(args=["status"])
        assert "definitely not json" in excinfo.value.message
