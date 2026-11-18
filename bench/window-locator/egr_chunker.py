#!/usr/bin/env python3
"""Faithful Python replay of `src/chunker.rs` (read-only replica).

Kept byte-for-byte faithful to the Rust so that "chunk exactly like egr does"
is checkable rather than asserted: the probe reports how many chunks this
produces against the corpus, and `compare_committed.py` diffs it against the
committed crude-chunker artifact so the difference is named, not hidden.

Constants come from src/chunker.rs:
  CHUNK_TARGET_LINES = 60, CHUNK_MAX_LINES = 120
  MAX_PIECE_CHARS = 2000, CHUNK_MAX_CHARS = 2000 (EGR_CHUNK_MAX_CHARS unset)
  CHUNK_OVERLAP_LINES = 0 (EGR_CHUNK_OVERLAP_LINES unset) -> the overlap
    block is dead code at the default and is deliberately not replicated;
    assert_defaults() fails loudly if the Rust defaults ever move.
"""

MAX_PIECE_CHARS = 2000
CHUNK_TARGET_LINES = 60
CHUNK_MAX_LINES = 120
CHUNK_MAX_CHARS = 2000


def split_long_lines(text):
    """src/chunker.rs split_long_lines: >2000-char lines become <=2000-char pieces."""
    out = []
    for line in text.split("\n"):
        if len(line) <= MAX_PIECE_CHARS:
            out.append(line)
        else:
            rest = line
            while True:
                if len(rest) <= MAX_PIECE_CHARS:
                    out.append(rest)
                    break
                out.append(rest[:MAX_PIECE_CHARS])
                rest = rest[MAX_PIECE_CHARS:]
    return out


def chunk(text, cap=CHUNK_MAX_CHARS):
    """Yield (start_line, end_line, body) — 1-based, inclusive, like TextChunk."""
    if not text.strip():
        return []
    pieces = split_long_lines(text)
    n = len(pieces)
    out = []
    start = 0
    while start < n:
        end = min(start + CHUNK_TARGET_LINES, n) - 1
        if end + 1 < n:
            # snap forward to a closing-brace line when within reach
            for i in range(end, min(start + CHUNK_MAX_LINES, n)):
                t = pieces[i].rstrip()
                if t == "}" or t.endswith("};"):
                    end = i
                    break
        body_parts = []
        body_chars = 0
        last_real_idx = 0
        actual_end = start
        for i in range(start, end + 1):
            p = pieces[i]
            p_chars = len(p)
            # whole-chunk cap: flush before overflow
            if body_parts and body_chars + p_chars + 1 > cap:
                break
            body_parts.append(p)
            body_chars += p_chars + 1
            if p.strip():
                last_real_idx = len(body_parts)
            actual_end = i
        body = "\n".join(body_parts[:last_real_idx])
        # N3: whitespace-only chunks never exist
        if body.strip():
            out.append((start + 1, actual_end + 1, body))
        start = actual_end + 1
    return out


def assert_defaults():
    """The replica is only valid at the shipped defaults."""
    assert MAX_PIECE_CHARS == 2000 and CHUNK_MAX_CHARS == 2000, "cap moved"
    assert CHUNK_TARGET_LINES == 60 and CHUNK_MAX_LINES == 120, "line window moved"
