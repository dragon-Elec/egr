"""The server must not outlive its usefulness.

opencode spawns one MCP server per connection and never reaps the previous one, so
a session's reconnects accumulate as live processes — measured 2026-11-26, twelve
pairs (egr-mcp at 85 MB plus free-search-mcp at 127 MB) in a single burst, ~2.5 GB,
which is what starved a rustc build. `EGR_MCP_IDLE_EXIT` bounds our half.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SERVER = [sys.executable, "-m", "egr_mcp.server"]


def _spawn(idle: str) -> subprocess.Popen[bytes]:
    env = dict(os.environ)
    env["EGR_MCP_IDLE_EXIT"] = idle
    env["PYTHONPATH"] = str(REPO / "egr-mcp")
    return subprocess.Popen(
        SERVER,
        stdin=subprocess.PIPE,  # held open: the client is "connected", just idle
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )


def test_an_idle_server_exits_on_its_own() -> None:
    idle_s = 1
    proc = _spawn(str(idle_s))
    try:
        started = time.monotonic()
        try:
            proc.wait(timeout=idle_s * 4 + 10)
        except subprocess.TimeoutExpired:  # pragma: no cover - failure path
            pytest.fail(
                "the server did not exit with an open stdin and no tool calls: "
                "EGR_MCP_IDLE_EXIT is not enforced, and every reconnect leaks a process"
            )
        elapsed = time.monotonic() - started
        assert proc.returncode == 0, f"exit status {proc.returncode}"
        # Generous: a cold import of fastmcp and pydantic takes ~1 s here.
        assert elapsed < idle_s * 4 + 10, f"took {elapsed:.1f}s"
    finally:
        if proc.poll() is None:  # pragma: no cover - cleanup
            proc.kill()
            proc.wait(timeout=5)


def test_the_guard_is_off_without_the_variable() -> None:
    """Default off: no env var, no thread, no surprise exit mid-session."""
    env = dict(os.environ)
    env.pop("EGR_MCP_IDLE_EXIT", None)
    env["PYTHONPATH"] = str(REPO / "egr-mcp")
    proc = subprocess.Popen(
        SERVER,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=3)
    finally:
        proc.kill()
        proc.wait(timeout=5)
