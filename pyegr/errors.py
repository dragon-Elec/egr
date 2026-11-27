"""Error families and the one JSON error envelope.

CLI.md's error contract, in one place: with ``--json`` every failure is exactly
one object on stdout and the process exits nonzero; usage failures exit 2,
command failures exit 1. Every command raises one of these types and the top
level renders it, so no call site can invent a second envelope shape or an
empty stdout.

The hint wording is ported from ``src/commands/mod.rs::default_hint`` — the
strings are user-facing and stable, so a caller branching on a hint keeps
working across the Rust and Python front ends.
"""

from __future__ import annotations

import json
from typing import TextIO

USAGE_EXIT = 2
COMMAND_EXIT = 1

#: The fallback hint for a malformed invocation. Spelled exactly like the
#: oracle's ``usage_fail`` so an agent matching on it keeps matching.
USAGE_HINT = "fix the arguments; see `egr --help`"


def default_hint(message: str) -> str:
    """Classify a failure message into the documented next step.

    Ported verbatim from the Rust class map (``default_hint``). Order matters:
    the first marker wins, because a daemon-loss message can also contain the
    word "index".
    """
    lowered = message.lower()
    if "empty query" in lowered:
        return "pass real search terms"
    if "nothing can match" in lowered:
        return "set at least one of --vector-weight / --lexical-weight above 0"
    if "no usable vulkan adapter" in lowered:
        # burn has NO CPU device since 2026-11-27 (flex deleted); ort is the only
        # CPU seat, so naming EGR_BURN_DEVICE would send an agent nowhere.
        return (
            "pass --infer-runtime ort to embed on the CPU seat, or install a "
            "working Vulkan ICD"
        )
    if "the daemon exited while scoring" in lowered:
        return (
            "read the last line of the daemon log named here — it says why the "
            "daemon died, and the same command in-process fails the same way"
        )
    if _is_daemon_loss(lowered):
        return "retry; if it keeps failing, pass --no-daemon to embed in-process"
    if "not indexed" in lowered or "index empty" in lowered:
        return "run `egr index <path>` for that root first"
    if "refusing to mix" in lowered:
        return "re-run `egr index --force` to rebuild with the current model"
    if "inconsistent" in lowered:
        return "re-run `egr index` to rebuild the vector file"
    if "not accessible" in lowered or "no such file" in lowered:
        return "check the path exists and is readable"
    return "run with --help for usage"


def _is_daemon_loss(message: str) -> bool:
    """True for losing the daemon mid-request (port of ``is_daemon_loss``).

    A permanent refusal is deliberately *not* in this class: retrying it is
    wrong advice, and the refusal text already names the real fix.
    """
    if (
        "the daemon exited while scoring" in message
        or "no usable vulkan adapter" in message
    ):
        return False
    if (
        "this refusal will not change by retrying" in message
        or "score request — permanent:" in message
        or "rebuild with `cargo build --release --features" in message
        or "does not support the" in message
        or "no embedder in this build matches model_id" in message
    ):
        return False
    markers = (
        "daemon",
        "connection closed before any request",
        "connection refused",
        "read frame",
        "declared frame length",
        "truncated frame",
        "did not answer",
        "did not come up",
    )
    return any(marker in message for marker in markers)


class EgrError(Exception):
    """Base class for every failure the CLI reports.

    ``message`` is the developer-facing reason (the oracle's ``{:#}`` anyhow
    chain collapses to the top message here); ``hint`` is the actionable next
    step. A subclass fixes the exit code, so callers never pass one.
    """

    exit_code: int = COMMAND_EXIT
    hint_text: str | None = None

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        # Only an explicit hint overrides the family default. Assigning
        # unconditionally would erase ``UsageError.hint_text`` with ``None``.
        if hint is not None:
            self.hint_text = hint

    @property
    def hint(self) -> str:
        return self.hint_text if self.hint_text is not None else default_hint(self.message)


class UsageError(EgrError):
    """Malformed invocation: rejected flag name *or* value. Exit 2."""

    exit_code = USAGE_EXIT
    hint_text = USAGE_HINT


class InvalidValueError(UsageError):
    """A flag parsed but its value is rejected (``--detail zzz``). Exit 2."""


class MissingSubcommandError(UsageError):
    """No verb was given. Exit 2, like the oracle's ``usage_fail``."""


class CitationFormatError(UsageError):
    """``verify`` was given something that is not ``PATH:LINE``. Exit 2."""


class CommandError(EgrError):
    """A well-formed command failed while running. Exit 1."""


class EmptyQueryError(CommandError):
    """A search/quick query with no searchable content. Exit 1."""


class NotIndexedError(CommandError):
    """The root has no index (or the requested path is absent from it). Exit 1."""


class DropIntentError(CommandError):
    """``drop`` could not tell what to remove. Exit 1, never a guess."""


class RenderError(CommandError):
    """A hit cannot be rendered without inventing a field. Exit 1."""


class UnsupportedError(CommandError):
    """A valid invocation this front end cannot execute yet. Exit 1.

    Raised only where another migration lane owns the pipeline; the message
    names the missing layer so the failure is a handoff, not a mystery.
    """


def error_object(message: str, hint: str) -> dict[str, dict[str, str]]:
    """The one envelope shape: ``{"error": {"message", "hint"}}``."""
    return {"error": {"message": message, "hint": hint}}


def encode_json(value: object) -> str:
    """Compact JSON with raw UTF-8, matching the hand-rolled Rust writer.

    ``json.dumps`` defaults would escape non-ASCII paths (``\\uXXXX``); the
    oracle emits them raw. Keys keep insertion order, which is why the
    callers build dicts in the documented order.
    """
    # jsonout rather than json.dumps: it renders Fixed floats at the oracle's
    # precision (-8.0210, not -8.021) and is otherwise the same compact writer.
    from .jsonout import dumps as json_dumps

    return json_dumps(value)


def render_failure(
    error: EgrError,
    *,
    json_mode: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Write exactly one failure rendering and return the process exit code.

    JSON mode: one compact object on **stdout**, always (CLI.md: an agent that
    pipes stdout must never get an empty stream plus a nonzero exit). Human
    mode: the oracle's ``Error: <message>`` on stderr; stdout stays empty.
    """
    if json_mode:
        stdout.write(encode_json(error_object(error.message, error.hint)) + "\n")
        stdout.flush()
    else:
        stderr.write(f"Error: {error.message}\n")
        stderr.flush()
    return error.exit_code
