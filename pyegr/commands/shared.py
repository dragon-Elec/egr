"""Helpers shared by two or more CLI verbs.

Split out of ``pyegr/cli.py`` so each verb's handler can live in its own module
without importing the parser module back. Nothing here imports ``pyegr.cli``:
the arrow is ``cli`` -> ``commands``, one way, which is what keeps
``python -m pyegr.cli`` free of an import cycle.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import TextIO

from ..errors import InvalidValueError

#: Model families `--embedder` accepts, in the order the usage message prints.
EMBEDDER_NAMES = ("f2llm", "gemma", "stub")

DEFAULT_SLICE_WORDS = 110


def default_embedder() -> str:
    """`EGR_EMBEDDER` or the shipped default, matching the Rust resolution order
    for the one case this module needs: naming the identity in `--dry-run`."""
    return os.environ.get("EGR_EMBEDDER") or "f2llm"


def no_daemon_requested(ns: argparse.Namespace) -> bool:
    """Whether this run must not touch a daemon socket at all (`--no-daemon`).

    The flag is honoured per verb, and the meaning is the caller's declaration,
    never a hint: `quick` runs the static table and the judge's one-shot child
    without a socket, `search` keeps it only where no embed is needed
    (`--embedder stub`, or `--vector-weight 0`), and `index` refuses it because
    a paged document embed has no one-shot transport.

    Deliberately NOT `EGR_NO_DAEMON`: that env form is the Rust front end's, and
    honouring it here would change `search`/`index` from working to refused for
    anyone who exports it. Named in CLI.md as a difference, not silently
    reinterpreted.
    """
    return bool(getattr(ns, "no_daemon", False))


def _ms_since(start: float) -> int:
    """Truncating milliseconds, as `Instant::elapsed().as_millis()`."""
    return int((time.perf_counter() - start) * 1000)


def _resolve_locator(flag: str | None) -> str:
    raw = flag if flag is not None else os.environ.get("EGR_LOCATOR")
    if raw is None:
        return "off"
    value = raw.strip().lower()
    if value in ("", "off"):
        return "off"
    if value in ("pick", "maxsim-rrf"):
        return value
    raise InvalidValueError(
        f"--locator must be one of: off (default), pick, maxsim-rrf (got '{value}')"
    )


def _clamp_k(value: int, err: TextIO) -> int:
    _check_usize("--k", value)
    clamped = min(100, max(1, value))
    if clamped != value:
        err.write(f"warning: k clamped {value} -> {clamped}\n")
    return clamped


def _check_usize(flag: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidValueError(f"{flag} must be a non-negative integer (got {value})")
