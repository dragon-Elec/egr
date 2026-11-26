"""``egr verify``: check a quoted citation against the live bytes.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). Byte offsets, not char
offsets; a deleted file is ``found:false`` + ``stale:"deleted"`` at exit 0
because that is a verification answer, not a command failure.
"""

from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from .. import errors, freshness
from ..errors import CitationFormatError, CommandError
from ..store import Store, StoreError


def _cmd_verify(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    path_line: str = ns.path_line
    quote: str = ns.quote
    # Dispatch-level check, exactly like the oracle: a citation that is not
    # PATH:LINE is a malformed invocation (exit 2), not a read error.
    if not _citation_is_well_formed(path_line):
        raise CitationFormatError(
            f"verify needs a PATH:LINE citation (got '{path_line}') — e.g. src/main.rs:42"
        )

    path_str, line_str = path_line.rsplit(":", 1)
    requested_line = int(line_str.strip())
    path = Path(path_str) if Path(path_str).is_absolute() else root / path_str

    try:
        raw = path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        verdict = _VerifyVerdict(
            found=False,
            byte_offset=None,
            line=None,
            crlf=False,
            stale="deleted",
        )
    except OSError as exc:
        # An unreadable file says nothing about the citation's truth, so it is a
        # command failure (exit 1), never `deleted`. Wording mirrors the oracle.
        reason = f"{exc.strerror} (os error {exc.errno})"
        raise CommandError(
            f"cannot read {path} — the citation cannot be checked: {reason}",
            hint=f"the citation cannot be checked: {reason}",
        ) from exc
    else:
        verdict = _verdict_in_bytes(raw, quote, requested_line)
        verdict = _VerifyVerdict(
            found=verdict.found,
            byte_offset=verdict.byte_offset,
            line=verdict.line,
            crlf=verdict.crlf,
            stale=_freshness_for_file(root, path),
        )

    if (
        verdict.line is None
        and not quiet
        and verdict.stale != "deleted"
        and path.exists()
    ):
        try:
            newlines = path.read_bytes().count(b"\n")
        except OSError:
            newlines = 0
        if requested_line > newlines:
            err.write(
                f"warning: {path}:{requested_line} is past EOF (file has {newlines} "
                "newlines) — quoting the file, not the line\n"
            )

    if json_mode:
        out.write(
            errors.encode_json(
                {
                    "found": verdict.found,
                    "byte_offset": verdict.byte_offset,
                    "line": verdict.line,
                    "crlf": verdict.crlf,
                    "stale": verdict.stale,
                }
            )
            + "\n"
        )
        return 0

    def human_opt(value: int | None) -> str:
        return "-" if value is None else str(value)

    out.write(f"found: {verdict.found}\n")
    out.write(f"byte_offset: {human_opt(verdict.byte_offset)}\n")
    out.write(f"line: {human_opt(verdict.line)}\n")
    out.write(f"crlf: {verdict.crlf}\n")
    out.write(f"stale: {verdict.stale}\n")
    return 0


@dataclass(frozen=True, slots=True)
class _VerifyVerdict:
    found: bool
    byte_offset: int | None
    line: int | None
    crlf: bool
    stale: str


def _verdict_in_bytes(raw: bytes, quote: str, requested_line: int) -> _VerifyVerdict:
    """Locate ``quote`` in ``raw`` bytes; port of ``verdict_in_bytes``."""
    crlf = b"\r\n" in raw
    newlines = raw.count(b"\n")
    if not raw:
        line_count = 0
    elif raw.endswith(b"\n"):
        line_count = newlines
    else:
        line_count = newlines + 1
    if requested_line > line_count:
        return _VerifyVerdict(False, None, None, crlf, "unknown")
    needle = quote.encode()
    offset = raw.find(needle) if needle else -1
    if offset < 0:
        return _VerifyVerdict(False, None, None, crlf, "unknown")
    line = raw[:offset].count(b"\n") + 1
    return _VerifyVerdict(True, offset, line, crlf, "unknown")


def _freshness_for_file(root: Path, path: Path) -> str:
    """Freshness against the index, or ``unknown`` when the root has none."""
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"read index {root}: {exc}") from exc
    if store is None:
        return "unknown"
    key = _canonical_or_self(path)
    with store:
        try:
            row = store.db.execute(
                "SELECT mtime, size FROM files WHERE path=?", (str(key),)
            ).fetchone()
        except sqlite3.Error as exc:
            raise CommandError(
                f"read the index's files table: {exc}",
                hint="the index database is unreadable; rerun `egr index`",
            ) from exc
    if row is None:
        return "unknown"
    return freshness.freshness_for(str(key), int(row[0]), int(row[1])).stale


def _canonical_or_self(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except OSError:
        return path


def _citation_is_well_formed(value: str) -> bool:
    """``PATH:LINE`` where LINE parses as ``usize``, like the oracle's dispatch.

    Rust's ``usize::from_str`` accepts a leading ``+`` and surrounding spaces
    and rejects ``-1`` and non-digits; the oracle turns all of those into the
    same exit-2 citation error, so this does too. ``str.isdigit`` alone would
    accept non-ASCII digits, hence the ``isascii`` guard.
    """
    head, sep, tail = value.rpartition(":")
    if not sep or not head:
        return False
    digits = tail.strip()
    if digits.startswith("+"):
        digits = digits[1:]
    if not (digits.isascii() and digits.isdigit()):
        return False
    # A line number past usize is a parse failure in the oracle's dispatch, so
    # it is the same usage error rather than a citation past EOF.
    return int(digits) <= 2**64 - 1
