"""Tests for the capability probe and the fleet status surface.

The probe exists because ``egr --version`` lies by omission: it reports
``0.7.0`` across many milestones, so a genuinely old installed 0.7.0 satisfies
a 0.7.0 floor while lacking ``quick`` and ``--judge``. These tests pin both
halves of that: the probe detects a binary that lacks the capability, and it
does not reject a binary that has it.
"""

from __future__ import annotations

import stat
from collections.abc import Generator
from pathlib import Path

import pytest

from egr_mcp.client import (
    EgrBinaryMissingError,
    EgrCapabilityError,
    EgrClient,
    check_capabilities,
    ensure_capabilities_ok,
    resolve_binary,
    shape_status_fleet,
)

try:
    BIN = str(resolve_binary())
except EgrBinaryMissingError:  # pragma: no cover - environment guard
    BIN = None

pytestmark = pytest.mark.skipif(
    BIN is None,
    reason="egr binary not found: set EGR_BIN or place egr on PATH",
)


def _write_stub(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.fixture(autouse=True)
def _clear_probe_caches() -> Generator[None, None, None]:
    """Probe verdicts are cached per binary path; each test starts clean."""
    from egr_mcp import client as client_mod

    client_mod._CAPABILITY_VERDICTS.clear()
    client_mod._VERSION_VERDICTS.clear()
    yield
    client_mod._CAPABILITY_VERDICTS.clear()
    client_mod._VERSION_VERDICTS.clear()


# ----------------------------------------------------------------------
# The probe
# ----------------------------------------------------------------------


class TestCapabilityProbe:
    def test_real_binary_passes(self) -> None:
        """The Nov 22 build has both capabilities; the probe must say so."""
        assert check_capabilities() == []
        assert ensure_capabilities_ok().startswith("egr ")

    def test_binary_without_quick_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An old binary that reports 0.7.0 but has no ``quick`` — exactly the
        case a version floor cannot catch."""
        stub = _write_stub(
            tmp_path / "egr-old",
            'if [ "$1" = "--version" ]; then echo "egr 0.7.0"; exit 0; fi\n'
            'if [ "$1" = "quick" ]; then\n'
            '  echo "error: unrecognized subcommand \'quick\'" >&2\n'
            "  exit 2\n"
            "fi\n"
            'echo "{\\"fleet\\":[]}"\n'
            "exit 0\n",
        )
        monkeypatch.setenv("EGR_BIN", str(stub))
        missing = check_capabilities()
        assert any("quick" in gap for gap in missing)

        with pytest.raises(EgrCapabilityError) as excinfo:
            ensure_capabilities_ok()
        err = excinfo.value
        assert "0.7.0" in err.message
        assert "quick" in err.message
        assert "rebuild" in err.message.lower() or "reinstall" in err.message.lower()
        assert "EGR_BIN" in err.message

    def test_quick_without_judge_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A binary whose ``quick`` predates ``--judge`` would silently rank
        with a different stage-2 than the docstring promises."""
        stub = _write_stub(
            tmp_path / "egr-nojudge",
            'if [ "$1" = "--version" ]; then echo "egr 0.7.0"; exit 0; fi\n'
            'if [ "$1" = "quick" ]; then\n'
            '  echo "Usage: egr quick [OPTIONS] <QUERY> <PATH>"\n'
            '  echo "      --k <K>  Top-k results"\n'
            "  exit 0\n"
            "fi\n"
            'echo "{\\"fleet\\":[]}"\n'
            "exit 0\n",
        )
        monkeypatch.setenv("EGR_BIN", str(stub))
        missing = check_capabilities()
        assert any("--judge" in gap for gap in missing), missing

    def test_malformed_fleet_json_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _write_stub(
            tmp_path / "egr-badfleet",
            'if [ "$1" = "--version" ]; then echo "egr 0.7.0"; exit 0; fi\n'
            'if [ "$1" = "quick" ]; then\n'
            '  echo "Usage: egr quick [OPTIONS]"; echo "      --judge <NAME>"\n'
            "  exit 0\n"
            "fi\n"
            'echo "not json at all"\n'
            "exit 0\n",
        )
        monkeypatch.setenv("EGR_BIN", str(stub))
        missing = check_capabilities()
        assert any("parseable JSON" in gap for gap in missing), missing

    def test_verdict_is_cached_per_binary(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second call must not re-probe the same binary (the probes cost a
        process spawn each)."""
        calls = tmp_path / "calls.log"
        stub = _write_stub(
            tmp_path / "egr-count",
            'if [ "$1" = "--version" ]; then echo "egr 0.7.0"; exit 0; fi\n'
            f'echo "$@" >> {calls}\n'
            'if [ "$1" = "quick" ]; then echo "--judge"; exit 0; fi\n'
            'echo "{\\"fleet\\":[]}"\n'
            "exit 0\n",
        )
        monkeypatch.setenv("EGR_BIN", str(stub))
        assert check_capabilities() == []
        first = calls.read_text().count("\n")
        assert check_capabilities() == []
        assert calls.read_text().count("\n") == first, "probe was not cached"

    def test_capability_error_carries_actionable_message(self) -> None:
        err = EgrCapabilityError(["no `quick` subcommand"], "egr 0.7.0")
        assert "no `quick` subcommand" in err.message
        assert "0.7.0" in err.message
        assert "cargo build --release" in err.message


# ----------------------------------------------------------------------
# Fleet status
# ----------------------------------------------------------------------


class TestFleetShaping:
    def test_daemons_are_selected_and_nulls_counted(self) -> None:
        raw = {
            "fleet": [
                {
                    "running": True,
                    "pid": 243068,
                    "uptime_s": 351,
                    "rss_mb": 784,
                    "requests_served": 21,
                    "socket": "/run/user/1000/egr/daemon.sock",
                    "residents": [
                        {
                            "model": "f2llm-80m",
                            "kind": "embedder",
                            "model_id": "f2llm-80m-q8:aaa:bbb",
                            "runtime": "ort",
                            "idle_s": 0,
                        }
                    ],
                },
                None,
            ]
        }
        shaped = shape_status_fleet(raw, "egr 0.7.0")
        assert shaped["count"] == 1
        assert shaped["not_answering"] == 1, "a dead node must be counted, not hidden"
        daemon = shaped["daemons"][0]
        assert daemon["pid"] == 243068
        assert daemon["rss_mb"] == 784
        assert daemon["residents"][0]["kind"] == "embedder"
        assert shaped["binary_version"] == "egr 0.7.0"

    def test_empty_fleet_is_a_normal_answer(self) -> None:
        shaped = shape_status_fleet({"fleet": []}, "egr 0.7.0")
        assert shaped == {
            "count": 0,
            "not_answering": 0,
            "daemons": [],
            "binary_version": "egr 0.7.0",
        }


class TestFleetLive:
    def test_fleet_json_parses_and_shapes(self) -> None:
        """Live call: the envelope must parse (the per-root ``status`` has a
        known trailing-brace defect; the fleet envelope does not) and shape."""
        client = EgrClient()
        out = client.status(fleet=True)
        assert "count" in out and "daemons" in out and "not_answering" in out
        assert isinstance(out["daemons"], list)
        for daemon in out["daemons"]:
            assert isinstance(daemon["pid"], int)
            assert daemon["uptime_s"] >= 0
            assert daemon["rss_mb"] > 0
            assert "residents" in daemon

    def test_fleet_does_not_require_an_index(self, tmp_path: Path) -> None:
        """Fleet is a daemon question, not a root question: an unindexed root
        must not turn it into an error."""
        client = EgrClient(root=tmp_path)
        out = client.status(fleet=True)
        assert "count" in out
