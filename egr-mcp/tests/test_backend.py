"""Backend selection and honest per-verb capability probing.

The wrapper drives two front ends: the Rust binary (the oracle) and the Python
port (``python -m pyegr.cli``). These tests pin the selection order, the argv a
ported call is built from, and the rule that a verb one backend cannot serve
fails with a named error that points at the other one, never with a traceback.
"""

from __future__ import annotations

import sys
from collections.abc import Generator
from typing import Any

import pytest

from egr_mcp import backend as backend_mod
from egr_mcp import client as client_mod
from egr_mcp.backend import PYEGR, RUST, VERBS, VERB_PROBES, repo_root
from egr_mcp.client import (
    EgrClient,
    EgrError,
    EgrTimeoutError,
    check_capabilities,
    ensure_capabilities_ok,
    ensure_verb_supported,
    resolve_backend,
)


@pytest.fixture(autouse=True)
def _clean_caches() -> Generator[None, None, None]:
    """Every test starts with no probe verdicts (they are process-global)."""
    caches = (
        client_mod._CAPABILITY_VERDICTS,
        client_mod._VERSION_VERDICTS,
        client_mod._PYEGR_VERDICTS,
    )
    for cache in caches:
        cache.clear()
    yield
    for cache in caches:
        cache.clear()


def _unavailable(verb: str) -> tuple[bool, str]:
    return False, "not wired yet"


def _timeout(verb: str) -> tuple[bool, str]:
    raise TimeoutError(["probe", "argv"], 3.0)


class TestSelection:
    def test_explicit_backend_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EGR_MCP_BACKEND", PYEGR)
        assert resolve_backend(RUST) == RUST

    def test_env_selects(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EGR_MCP_BACKEND", " PYEGR ")
        monkeypatch.delenv("EGR_BIN", raising=False)
        assert resolve_backend() == PYEGR

    def test_egr_bin_means_rust(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """EGR_BIN has only ever named the Rust executable; do not switch front
        ends under a binary pin."""
        monkeypatch.delenv("EGR_MCP_BACKEND", raising=False)
        monkeypatch.setenv("EGR_BIN", "/some/egr")
        assert resolve_backend() == RUST

    def test_default_falls_back_to_pyegr_when_importable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EGR_MCP_BACKEND", raising=False)
        monkeypatch.delenv("EGR_BIN", raising=False)
        monkeypatch.setattr(backend_mod, "pyegr_importable", lambda **_: True)
        assert resolve_backend() == PYEGR

    def test_default_falls_back_to_rust_when_not_importable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EGR_MCP_BACKEND", raising=False)
        monkeypatch.delenv("EGR_BIN", raising=False)
        monkeypatch.setattr(backend_mod, "pyegr_importable", lambda **_: False)
        assert resolve_backend() == RUST

    def test_bad_env_value_is_a_named_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EGR_MCP_BACKEND", "pyeegr")
        with pytest.raises(EgrError) as excinfo:
            resolve_backend()
        message = excinfo.value.message
        assert "pyeegr" in message
        assert "pyegr" in message and "rust" in message

    def test_client_rejects_bad_pin_at_construction(self) -> None:
        with pytest.raises(EgrError):
            EgrClient(backend="nope")


class TestCommandShape:
    """The ported call is the binary's argv behind an interpreter prefix."""

    def test_prefix_and_pythonpath(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured: dict[str, Any] = {}

        def fake_run(command, **kwargs):  # noqa: ANN001, ANN201
            captured["command"] = command
            captured["env"] = kwargs.get("env")

            class Done:
                stdout = '{"root": "/tmp/x", "indexed": false, "daemon": null}'
                stderr = ""
                returncode = 0

            return Done()

        monkeypatch.setattr(client_mod, "ensure_version_ok", lambda *_: "egr 0.9.1")
        monkeypatch.setattr(client_mod, "ensure_verb_supported", lambda *_: None)
        monkeypatch.setattr(client_mod.subprocess, "run", fake_run)
        out = EgrClient(root="/tmp/x", backend=PYEGR).status()
        assert out["indexed"] is False
        command = captured["command"]
        assert command[:4] == [sys.executable, "-P", "-m", "pyegr.cli"]
        assert command[4:] == [
            "--quiet", "--json", "--root", "/tmp/x", "status",
        ]
        env = captured["env"]
        assert env is not None and str(repo_root()) in env["PYTHONPATH"]

    def test_pass_root_false_is_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def fake_run(command, **kwargs):  # noqa: ANN001, ANN201
            captured["command"] = command

            class Done:
                stdout = '{"query":"q","k":1,"results":[]}'
                stderr = ""
                returncode = 0

            return Done()

        monkeypatch.setattr(client_mod, "ensure_version_ok", lambda *_: "egr 0.9.1")
        monkeypatch.setattr(client_mod, "ensure_verb_supported", lambda *_: None)
        monkeypatch.setattr(client_mod.subprocess, "run", fake_run)
        EgrClient(root="/tmp/x", backend=PYEGR).run_egr(
            ["status"], pass_root=False
        )
        assert "--root" not in captured["command"]


class TestVerbGate:
    def test_unavailable_verb_names_both_backends(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client_mod, "probe_verb", _unavailable)
        with pytest.raises(EgrError) as excinfo:
            ensure_verb_supported(PYEGR, "quick")
        message = excinfo.value.message
        assert "`quick`" in message
        assert "not wired yet" in message
        assert "pyegr" in message
        assert "EGR_MCP_BACKEND=rust" in message, "the hint must name the other backend"

    def test_served_verb_does_not_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client_mod, "probe_verb", lambda verb: (True, ""))
        ensure_verb_supported(PYEGR, "quick")

    def test_rust_serves_every_verb_without_probing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(verb: str) -> tuple[bool, str]:
            raise AssertionError("the Rust backend has no per-verb probe")

        monkeypatch.setattr(client_mod, "probe_verb", boom)
        for verb in VERBS:
            ensure_verb_supported(RUST, verb)

    def test_verdict_is_cached(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[str] = []

        def probe(verb: str) -> tuple[bool, str]:
            calls.append(verb)
            return True, ""

        monkeypatch.setattr(client_mod, "probe_verb", probe)
        for _ in range(2):
            ensure_verb_supported(PYEGR, "search")
        assert calls == ["search"]

    def test_probe_timeout_is_translated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client_mod, "probe_verb", _timeout)
        with pytest.raises(EgrTimeoutError) as excinfo:
            ensure_verb_supported(PYEGR, "search")
        assert excinfo.value.command == ["probe", "argv"]
        assert excinfo.value.timeout == 3.0

    def test_every_known_verb_has_a_probe(self) -> None:
        assert set(VERB_PROBES) == set(VERBS)


class TestCapabilityShape:
    def test_pyegr_gaps_name_the_verb(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With every verb stubbed out, the gap list names each one."""
        monkeypatch.setenv("EGR_MCP_BACKEND", PYEGR)
        monkeypatch.setattr(client_mod, "probe_verb", _unavailable)
        gaps = check_capabilities()
        assert len(gaps) == len(VERBS)
        for verb in VERBS:
            assert any(f"`{verb}`" in gap for gap in gaps)

    def test_pyegr_capability_error_points_at_rust(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EGR_MCP_BACKEND", PYEGR)
        monkeypatch.setattr(client_mod, "ensure_version_ok", lambda *_: "egr 0.9.1")
        monkeypatch.setattr(
            client_mod, "check_capabilities", lambda *_: ["`quick`: lane missing"]
        )
        with pytest.raises(EgrError) as excinfo:
            ensure_capabilities_ok()
        message = excinfo.value.message
        assert "pyegr" in message and "rust" in message
        assert "cargo build --release" not in message

    def test_live_pyegr_serves_the_ported_verbs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The verbs this checkout implements answer their sentinels. ``quick``
        is deliberately not asserted: it is a separate migration lane and the
        probe's job is to report the truth, not to pin the tree's state."""
        pytest.importorskip("pyegr.cli")
        monkeypatch.setenv("EGR_MCP_BACKEND", PYEGR)
        monkeypatch.delenv("EGR_BIN", raising=False)
        gaps = " ".join(check_capabilities())
        for verb in ("search", "index", "status", "drop", "verify"):
            assert f"`{verb}`" not in gaps, gaps


class TestShadowing:
    def test_a_projects_own_pyegr_does_not_shadow_the_checkout(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``-P`` + PYTHONPATH: a cwd carrying its own ``pyegr/`` must not be
        imported instead of the checkout (found by hand in the quick probe)."""
        pytest.importorskip("pyegr.cli")
        shadow = tmp_path / "shadow"
        (shadow / "pyegr").mkdir(parents=True)
        (shadow / "pyegr" / "__init__.py").write_text(
            "raise RuntimeError('the shadow package was imported')\n"
        )
        root = tmp_path / "root"
        root.mkdir()
        monkeypatch.chdir(shadow)
        out = EgrClient(root=str(root), backend=PYEGR).status()
        assert out["indexed"] is False
