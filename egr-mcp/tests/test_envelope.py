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
    resolve_binary,
    shape_quick_results,
    shape_search_results,
)

try:
    BIN = str(resolve_binary())
except EgrBinaryMissingError:  # pragma: no cover - environment guard
    BIN = None

#: The checkout's probe corpus, resolved from THIS file rather than the cwd.
#: The test used ``../probe/corpus`` and so failed with "path not accessible"
#: whenever pytest ran from the repo root (the documented gate command) instead
#: of ``egr-mcp/`` — a path that depends on where the runner started is not a
#: fixture, it is an accident waiting for the next harness.
_PROBE_CORPUS = Path(__file__).resolve().parents[2] / "probe" / "corpus"


# ----------------------------------------------------------------------
# status --json parses as-is, with and without a resident daemon
# ----------------------------------------------------------------------


class TestStatusEnvelopeParses:
    """`egr status --json` once emitted one surplus '}' whenever a daemon was
    resident (3 open / 4 close braces), so the envelope was invalid JSON
    exactly when the daemon answer mattered. Fixed in the binary at 60932cb.

    These tests assert the boundary parses the bytes *as printed*, in both
    states, so a re-break fails here loudly instead of being healed by a shim.
    There is deliberately no repair path in client.py to fall back on.
    """

    @staticmethod
    def _raw_status(root: Path) -> str:
        """The exact stdout of `status --json`, bypassing the client."""
        import subprocess

        if BIN is None:  # pragma: no cover - module-level skip already covers
            pytest.skip("egr binary not found")
        proc = subprocess.run(
            [BIN, "--quiet", "--json", "--root", str(root), "status"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        return proc.stdout

    def test_braces_are_balanced_idle(self) -> None:
        """Idle: no daemon answer, and the envelope must still be balanced."""
        if BIN is None:
            pytest.skip("egr binary not found")
        raw = self._raw_status(Path("/tmp/opencode"))
        assert raw.count("{") == raw.count("}"), (
            f"unbalanced JSON from `status --json`: {raw.count('{')} open / "
            f"{raw.count('}')} close\n{raw[:400]}"
        )
        json.loads(raw)  # raises if the wire format regressed

    def test_parses_with_a_resident_daemon(self) -> None:
        """The regression that mattered: a live daemon must not corrupt the
        envelope, and `socket` must stay inside the daemon object."""
        if BIN is None:
            pytest.skip("egr binary not found")
        client = EgrClient(root="/tmp/opencode")
        # A quick call guarantees a daemon with a resident, so the branch that
        # used to emit the extra brace is the branch under test.
        client.quick(query="token", path=str(_PROBE_CORPUS), k=1)
        raw = self._raw_status(Path("/tmp/opencode"))
        assert raw.count("{") == raw.count("}"), (
            f"unbalanced JSON with a live daemon: {raw.count('{')} open / "
            f"{raw.count('}')} close\n{raw[:400]}"
        )
        parsed = json.loads(raw)
        assert parsed["daemon"]["running"] is True
        assert "socket" in parsed["daemon"], "socket must be nested in daemon"
        assert "socket" not in parsed, "socket must not escape to the top level"

    def test_client_status_does_not_need_a_repair(self) -> None:
        """End-to-end through the shim: the parsed dict comes back intact."""
        if BIN is None:
            pytest.skip("egr binary not found")
        client = EgrClient(root="/tmp/opencode")
        out = client.status()
        assert "indexed" in out
        assert "daemon" in out
        assert "binary_version" in out

    def test_malformed_envelope_still_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The other half of the rule: with no repair path, a genuinely broken
        envelope must raise rather than be silently accepted."""
        stub = tmp_path / "egr-badjson"
        stub.write_text('#!/bin/sh\necho \'{"a":1}}\'\nexit 0\n')
        stub.chmod(0o755)
        monkeypatch.setenv("EGR_BIN", str(stub))
        client = EgrClient(root=tmp_path)
        with pytest.raises(EgrJsonError):
            client.run_egr(args=["status"])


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
