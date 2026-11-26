"""Suite-level setup: what a run needs from the environment, and what it skips.

Two things live here, and both are about the suite telling the truth:

* **fastmcp is optional for most of the suite.** The client and the shaping
  functions are MCP-free by design, so a runner without fastmcp can still
  exercise everything except the server-wiring tests. Those are marked
  ``requires_fastmcp`` and SKIPPED with the install command, rather than failing
  on an import inside the test body: a suite that cannot start reads as "zero
  coverage reported as two failures", which is worse than no suite, and a
  traceback says nothing about *why* the environment is thin.
* **The suite spawns real daemons, so it must not use the default socket.**
  A daemon left on the operator's default socket outlives the run and holds
  ~300 MB; measured on this box, one sat at 939 MB for 31 minutes. Each session
  gets a private socket directory and points ``EGR_TEST_FLEET_DIRS`` at it, so
  ``status --fleet`` sees only this run's daemons. Teardown stops what the run
  started.

Nothing here weakens a test: a skipped test names the reason and the fix, and
every assertion still runs when the dependency is present.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

#: Marker applied to tests that import ``egr_mcp.server`` (and therefore need
#: fastmcp). Declared in ``pytest_configure`` so ``--strict-markers`` stays on.
_FASTMCP_MARKER = "requires_fastmcp"

_FASTMCP_MISSING = (
    "egr-mcp's server tests need fastmcp, which is not installed in this "
    f"interpreter ({sys.executable}). Fix: build the package venv — "
    "`python -m venv .venv && .venv/bin/pip install -e '.[test]'` — or "
    "`pip install 'fastmcp==4.2.4'`. The client and shaping tests run without "
    "it, so this skip is one environment gap, not a code failure."
)

#: Seconds allowed for a daemon stop at teardown; the stop is a control op.
_STOP_TIMEOUT_SECONDS = 30.0


def _have_module(name: str) -> bool:
    """True when ``name`` is importable, without importing it.

    ``find_spec`` is the right probe here: the real import (and its ~0.3 s of
    pydantic/starlette) happens in the tests that need it, and a package that
    is present but broken still counts as present — that failure belongs to
    the test, not to this skip.
    """
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{_FASTMCP_MARKER}: needs the fastmcp package (imports egr_mcp.server)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip the fastmcp-dependent tests, with the reason attached."""
    if _have_module("fastmcp"):
        return
    skip = pytest.mark.skip(reason=_FASTMCP_MISSING)
    for item in items:
        if item.get_closest_marker(_FASTMCP_MARKER) is not None:
            item.add_marker(skip)


def _scratch_parent() -> str | None:
    """Prefer the approved scratch dir; ``None`` lets tempfile choose."""
    scratch = Path("/tmp/opencode")
    return str(scratch) if scratch.is_dir() and os.access(scratch, os.W_OK) else None


@pytest.fixture(scope="session", autouse=True)
def _session_socket() -> Iterator[Path]:
    """Put this run's daemons on a private socket, and stop them afterwards.

    ``setdefault`` semantics: an operator who exported ``EGR_SOCKET`` keeps it
    (and owns the cleanup). Both knobs are restored on teardown so a later
    in-process test never inherits this run's paths.
    """
    directory = Path(tempfile.mkdtemp(prefix="egr-mcp-tests-", dir=_scratch_parent()))
    directory.chmod(0o700)
    socket_path = directory / "d.sock"
    saved = {
        name: os.environ.get(name)
        for name in ("EGR_SOCKET", "EGR_TEST_FLEET_DIRS")
    }
    for name in saved:
        os.environ.setdefault(name, str(socket_path if name == "EGR_SOCKET" else directory))
    try:
        yield socket_path
    finally:
        _stop_private_daemon(socket_path)
        for name, previous in saved.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
        shutil.rmtree(directory, ignore_errors=True)


def _stop_private_daemon(socket_path: Path) -> None:
    """Ask the daemon on ``socket_path`` to exit; report, never raise.

    A daemon that is not running answers "nothing to stop" at exit 0, so the
    only interesting case is a failure to *find* a binary at all — and that is
    already a named error in the tests that need one.
    """
    from egr_mcp.client import EgrBinaryMissingError, EgrError, resolve_binary

    try:
        binary = str(resolve_binary())
    except EgrBinaryMissingError:
        return
    command = [binary, "serve", "--socket", str(socket_path), "--stop"]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_STOP_TIMEOUT_SECONDS,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"warning: could not stop the test daemon: {exc}", file=sys.stderr)
        return
    if proc.returncode != 0:
        print(
            "warning: `egr serve --stop` exited "
            f"{proc.returncode}: {proc.stderr.strip()[-300:]}",
            file=sys.stderr,
        )
