"""Chunker: text -> embedding-sized chunks.

Ported from src/chunker.rs and required to be byte-identical: chunk boundaries
feed the document digest and every stored vector, so a difference invalidates
every measurement in the repo. The parity test against the Rust binary is the
contract, not this docstring.

No AST parsing. Sliding line window with brace-aware snapping, so minified JS,
prose and logs all work.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

CHUNK_TARGET_LINES = 60
CHUNK_MAX_LINES = 120
MAX_PIECE_CHARS = 2000
CHUNK_MAX_CHARS = 2000
CHUNK_OVERLAP_LINES = 0


def chunk_max_chars() -> int:
    """EGR_CHUNK_MAX_CHARS, clamped to 500..=20000, else the constant."""
    try:
        n = int(os.environ.get("EGR_CHUNK_MAX_CHARS", ""))
    except ValueError:
        return CHUNK_MAX_CHARS
    return n if 500 <= n <= 20000 else CHUNK_MAX_CHARS


def chunk_overlap_lines() -> int:
    """EGR_CHUNK_OVERLAP_LINES, clamped to 0..=20, else the constant."""
    try:
        n = int(os.environ.get("EGR_CHUNK_OVERLAP_LINES", ""))
    except ValueError:
        return CHUNK_OVERLAP_LINES
    return n if 0 <= n <= 20 else CHUNK_OVERLAP_LINES


@dataclass(frozen=True)
class TextChunk:
    start_line: int  # 1-based
    end_line: int  # inclusive
    text: str


def split_long_lines(text: str) -> list[str]:
    """Split on newlines, cutting any line over MAX_PIECE_CHARS at char
    boundaries so line math stays consistent for CJK and minified bundles."""
    out: list[str] = []
    for line in text.split("\n"):
        if len(line) <= MAX_PIECE_CHARS:
            out.append(line)
            continue
        rest = line
        while True:
            if len(rest) <= MAX_PIECE_CHARS:
                out.append(rest)
                break
            out.append(rest[:MAX_PIECE_CHARS])
            rest = rest[MAX_PIECE_CHARS:]
    return out


def chunk(text: str) -> list[TextChunk]:
    if not text.strip():
        return []

    pieces = split_long_lines(text)
    cap = chunk_max_chars()
    overlap = chunk_overlap_lines()
    n = len(pieces)
    out: list[TextChunk] = []
    start = 0
    prev: tuple[int, int] | None = None

    while start < n:
        end = min(start + CHUNK_TARGET_LINES, n) - 1

        # Snap forward to a closing-brace line when one is within reach.
        if end + 1 < n:
            for i in range(end, min(start + CHUNK_MAX_LINES, n)):
                t = pieces[i].rstrip()
                if t == "}" or t.endswith("};"):
                    end = i
                    break

        # Overlap head: copy up to `overlap` tail lines of the previous chunk in,
        # so a phrase that straddles a boundary still lands whole in one chunk.
        fe = start
        if overlap > 0 and prev is not None:
            pf, pe = prev
            if pe + 1 == start:
                prev_len = pe + 1 - pf
                own = end + 1 - start
                fixed = min(overlap, max(own - 1, 0), prev_len)
                if fixed > 0:
                    lo = pe + 1 - fixed
                    sel: int | None = None
                    cnt = 0
                    i = pe + 1
                    while i > lo and cnt < fixed:
                        i -= 1
                        if pieces[i].strip():
                            sel = i
                            cnt += 1
                    if sel is not None:
                        fe = sel

                        def ov_chars(f: int) -> int:
                            return sum(len(pieces[x]) + 1 for x in range(f, start))

                        first_own = len(pieces[start]) + 1
                        # Drop copied lines from the front until the first own
                        # line fits; a copy is still embedded in the previous chunk.
                        while fe < start and ov_chars(fe) + first_own > cap:
                            fe += 1

        parts: list[str] = []
        body_chars = 0
        last_real = 0  # index into parts, exclusive
        actual_end = fe
        for i in range(fe, end + 1):
            p = pieces[i]
            p_chars = len(p)
            # Whole-chunk cap: flush before overflow; the piece that did not fit
            # starts the next chunk (pieces are <= MAX_PIECE_CHARS, so one fits).
            if parts and body_chars + p_chars + 1 > cap:
                break
            parts.append(p)
            body_chars += p_chars + 1
            if p.strip():
                last_real = len(parts)
            actual_end = i

        body = "\n".join(parts[:last_real])

        if body.strip():
            out.append(
                TextChunk(
                    start_line=fe + 1,
                    end_line=actual_end + 1,
                    text=body,
                )
            )
            # Only the immediately preceding chunk may be copied from, and only
            # when more than `overlap` lines remain after it, so a chunk made
            # purely of copies is never emitted.
            prev = (fe, actual_end) if n > actual_end + overlap + 1 else None
        else:
            prev = None

        start = actual_end + 1  # always advances by at least one line

    return out
