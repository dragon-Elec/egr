"""Which front end the MCP wrapper drives: the Rust binary or the Python port.

Both are invoked the same way, an argv list with no shell, so the difference is
the command prefix and how a verb's support is probed. Keeping that here leaves
:mod:`egr_mcp.client` as process plumbing and :mod:`egr_mcp.shaping` as the pure
boundary.

Selection, first match wins:

1. an explicit ``backend=`` on :class:`~egr_mcp.client.EgrClient` (tests),
2. ``EGR_MCP_BACKEND`` (``pyegr`` | ``rust``),
3. ``rust`` when ``EGR_BIN`` is set, because that variable only ever named the
   executable,
4. ``pyegr`` when ``python -m pyegr.cli`` imports in this environment, else
   ``rust``.

Rule 4 is a probe, not a guess: a checkout without the port (or a venv without
numpy) falls back to the binary instead of failing every call on an ImportError.

Probes raise the builtin ``TimeoutError(command, limit)``; ``client.py``
translates that once into ``EgrTimeoutError``, which is why this module needs
nothing from the client.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

#: Environment variable that pins the backend. Unset means auto-select.
BACKEND_ENV = "EGR_MCP_BACKEND"

PYEGR = "pyegr"
RUST = "rust"
BACKENDS = (PYEGR, RUST)

#: Verbs the wrapper can build argv for. The Rust binary serves all of them.
VERBS = ("quick", "search", "index", "status", "drop", "verify")

#: Sentinels used to ask the port whether it really executes a verb. Each one
#: fails in the verb's own validation or bounds its work, so a served verb
#: never reaches the walker/embedder. ``quick`` is bounded twice: one byte of
#: input and a one-second budget.
VERB_PROBES: dict[str, tuple[str, ...]] = {
    "quick": ("quick", "x", ".", "--max-bytes", "1", "--budget", "1"),
    "search": ("search", ""),
    "index": ("index", "/nonexistent/egr-mcp-probe", "--dry-run"),
    "status": ("status", "--fleet"),
    "drop": ("drop",),
    "verify": ("verify", "not-a-citation", "--quote", "x"),
}

#: The port's ``UnsupportedError`` wording. Matched because the class is
#: internal and the envelope carries only message + hint. When a lane lands the
#: message disappears and the probe flips without a table edit.
UNSUPPORTED_MARKERS = (
    "not in this tree yet",
    "this front end has no",
    "needs the Python",
)


def repo_root() -> Path:
    """The checkout this package lives in (``<repo>/egr-mcp/egr_mcp/backend.py``)."""
    return Path(__file__).resolve().parents[2]


def pyegr_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Copy ``base`` and put this checkout on ``PYTHONPATH``.

    An existing ``PYTHONPATH`` stays after ours, so an explicit user path still
    applies where the checkout does not shadow it.
    """
    env = dict(os.environ if base is None else base)
    root = str(repo_root())
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = root if not existing else os.pathsep.join((root, existing))
    return env


def normalize_backend(value: str) -> str:
    """Lower-case and validate one backend name.

    :raises ValueError: when ``value`` is neither ``pyegr`` nor ``rust``.
    """
    normalized = value.strip().lower()
    if normalized not in BACKENDS:
        raise ValueError(
            f"unknown backend {value!r}: must be one of {', '.join(BACKENDS)}"
        )
    return normalized


_IMPORT_VERDICT: bool | None = None


def pyegr_importable(timeout: float = 15.0) -> bool:
    """True when ``python -m pyegr.cli`` can import from this checkout.

    One interpreter start, once per process. A timeout or nonzero exit means
    "not usable", and the caller falls back to the binary.
    """
    global _IMPORT_VERDICT
    if _IMPORT_VERDICT is not None:
        return _IMPORT_VERDICT
    command = [sys.executable, "-P", "-c", "import pyegr.cli"]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            env=pyegr_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        _IMPORT_VERDICT = False
        return False
    _IMPORT_VERDICT = proc.returncode == 0
    return _IMPORT_VERDICT


def resolve_backend(explicit: str | None = None) -> str:
    """Pick the backend for one call; see the module docstring for the order.

    :raises ValueError: when ``EGR_MCP_BACKEND`` (or ``explicit``) is invalid.
    """
    if explicit:
        return normalize_backend(explicit)
    raw = os.environ.get(BACKEND_ENV)
    if raw:
        return normalize_backend(raw)
    if os.environ.get("EGR_BIN"):
        return RUST
    return PYEGR if pyegr_importable() else RUST


def command_prefix(backend: str, rust_binary: str) -> list[str]:
    """The argv prefix: the binary, or this interpreter running the port.

    ``-P`` keeps the server's cwd off ``sys.path``. ``python -m`` otherwise
    puts it first, so a project containing a ``pyegr/`` directory would shadow
    the checkout ``PYTHONPATH`` names.
    """
    if backend == RUST:
        return [rust_binary]
    return [sys.executable, "-P", "-m", "pyegr.cli"]


def child_env(backend: str, base: dict[str, str] | None = None) -> dict[str, str]:
    """Child environment: ``EGR_QUIET`` plus the port's ``PYTHONPATH``."""
    env = dict(os.environ if base is None else base)
    env["EGR_QUIET"] = "1"  # belt-and-braces alongside --quiet
    return pyegr_env(env) if backend == PYEGR else env


def identity(backend: str, rust_binary: str) -> str:
    """Cache key: the thing a probe verdict depends on."""
    return f"{backend}:{rust_binary if backend == RUST else sys.executable}"


def _tail(text: str, limit: int = 300) -> str:
    return text if len(text) <= limit else text[-limit:]

def _run_probe(
    prefix: list[str],
    args: list[str],
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> str:
    """Run a cheap probe (help text / control op) and return combined output."""
    command = [*prefix, *args]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(command, timeout) from None
    return f"{proc.stdout}\n{proc.stderr}"


def probe_quick_judge(binary: str) -> str | None:
    """``quick`` exists AND carries ``--judge``: one probe, two facts."""
    text = _run_probe([binary], ["quick", "--help"])
    if "--judge" not in text:
        if "quick" in text and "Usage:" in text:
            return "`quick` exists but has no `--judge` flag"
        return "no `quick` subcommand (this build predates index-free search)"
    return None


def probe_fleet(binary: str) -> str | None:
    """``status --fleet --json`` must emit an object with a ``fleet`` array."""
    text = _run_probe([binary], ["--quiet", "--json", "status", "--fleet"])
    if "--fleet" in text and "unexpected argument" in text:
        return "no `status --fleet` flag (cannot list daemons)"
    try:
        parsed = json.loads(text.strip())
    except json.JSONDecodeError:
        return "`status --fleet --json` did not emit parseable JSON"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("fleet"), list):
        return "`status --fleet --json` did not emit a `fleet` array"
    return None


def probe_verb(verb: str) -> tuple[bool, str]:
    """Ask the port whether it really executes ``verb``, then classify.

    A non-unsupported failure (empty query, ambiguous drop intent) still proves
    the verb reached its own logic, so it counts as served; an
    ``UnsupportedError`` does not. A crash is a gap with the evidence attached,
    never silently taken as success.
    """
    command = [
        *command_prefix(PYEGR, ""),
        "--quiet",
        "--json",
        *VERB_PROBES[verb],
    ]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30.0,
            shell=False,
            env=child_env(PYEGR),
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(command, 30.0) from None
    if proc.returncode == 0:
        return True, ""
    text = proc.stdout.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False, (
            f"probe `{' '.join(VERB_PROBES[verb])}` exited {proc.returncode} "
            f"without a JSON envelope (stdout {text[:160]!r}, "
            f"stderr {_tail(proc.stderr)!r})"
        )
    error = parsed.get("error") if isinstance(parsed, dict) else None
    message = str(error.get("message", "")).strip() if isinstance(error, dict) else ""
    if any(marker in message for marker in UNSUPPORTED_MARKERS):
        return False, message or "the front end reports the verb is not implemented"
    return True, ""
