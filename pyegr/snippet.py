"""The one-line ``match`` object a hit carries, and the verbatim ``quote``.

Port of ``src/snippet.rs``. Three fields are easy to confuse, so this module is
the single place that keeps them apart:

* ``line`` — absolute source line the locator points at (chunk start + offset).
* ``text`` — a RENDERING: a ~160-char window, newlines flattened to spaces,
  ``…`` added when trimmed. Never quote it back as source.
* ``quote`` — the complete source line ``line`` refers to, copied from the
  chunk body, hard-capped at :data:`QUOTE_MAX` chars. When capped,
  ``quote_truncated`` says so rather than putting ``…`` inside the quote.

Invariant: ``quote is None`` if and only if ``locator is Locator.PREVIEW``.
A preview's ``line`` is the chunk START while its ``text`` comes from the first
non-blank line, so the two disagree about which line they describe; quoting the
start line would fabricate a citation.

The three locators are genuine states, not decoration:

``term``
    The lexical (BM25) leg supported this chunk, so the token occurrence is part
    of WHY the hit ranked.
``occurrence``
    An already-ranked (rerank/static) hit where a query token genuinely occurs
    in the chunk body, but the occurrence is not what ranked it. A caller that
    needs certainty filters on ``term``.
``preview``
    No query token occurs in the body: a generated preview, not a locator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TextIO

from .render import rust_lines

#: Hard cap on the rendered window, in CHARS (not bytes).
SNIPPET_MAX = 160

#: Hard cap on ``quote``, in CHARS so a CJK or emoji line is capped like a Latin
#: one. 200 is longer than any real source line and short enough that 100 hits
#: cannot blow up the output.
QUOTE_MAX = 200

ELLIPSIS = "…"


class Locator(StrEnum):
    """How strong the claim behind ``line`` is."""

    TERM = "term"
    OCCURRENCE = "occurrence"
    PREVIEW = "preview"


@dataclass(frozen=True, slots=True)
class MatchSnippet:
    """One located (or previewed) line for a hit."""

    line: int
    text: str
    quote: str | None
    quote_truncated: bool
    locator: Locator

    @property
    def synthetic(self) -> bool:
        """The pre-0.9 flag, DERIVED from ``locator`` so the two cannot drift."""
        return self.locator is Locator.PREVIEW


def lexical_snippet(body: str, start_line: int, tokens: list[str]) -> MatchSnippet:
    """Term-centred snippet for a lexical hit."""
    return located_snippet(body, start_line, tokens, Locator.TERM)


def occurrence_snippet(body: str, start_line: int, tokens: list[str]) -> MatchSnippet:
    """Locator for an already-ranked hit whose body does contain a query token.

    Scanning the chunk body (not the judge's whitespace-joined slice, which has
    no newlines and could only ever yield the chunk-start line) is what makes a
    genuine line available. The claim is still ``occurrence``: the judge scored
    slice semantics, so this line is not why the hit ranked.
    """
    return located_snippet(body, start_line, tokens, Locator.OCCURRENCE)


def preview_snippet(body: str, start_line: int) -> MatchSnippet:
    """Preview for a vector-only hit: first non-blank body line, cap 160 chars."""
    raw = next((line for line in rust_lines(body) if line.strip()), "")
    text = raw[:SNIPPET_MAX]
    if len(raw) > SNIPPET_MAX:
        text += ELLIPSIS
    return MatchSnippet(
        line=start_line,
        text=text,
        # Nothing to quote: `line` is the chunk start while `text` is the first
        # NON-BLANK line, which may be several lines later.
        quote=None,
        quote_truncated=False,
        locator=Locator.PREVIEW,
    )


def snippet_for(
    body: str,
    start_line: int,
    tokens: list[str],
    *,
    leg_lexical: bool,
    allow_occurrence: bool = False,
) -> MatchSnippet:
    """Pick the locator the caller is entitled to claim.

    ``search`` offers only ``term`` or ``preview`` (a semantic hit is labelled a
    preview even when a token happens to occur). ``quick`` sets
    ``allow_occurrence`` because its reranked bodies are real text, so a genuine
    line exists to name.
    """
    if leg_lexical:
        return lexical_snippet(body, start_line, tokens)
    if allow_occurrence:
        return occurrence_snippet(body, start_line, tokens)
    return preview_snippet(body, start_line)


def quote_of_line(
    body: str, start_line: int, line: int, *, err: TextIO | None = None
) -> tuple[str, bool] | None:
    """The verbatim body line ``line`` refers to, and whether it was capped.

    ``None`` when the offset is outside the body: the index's line math and the
    body disagree, which is an inconsistency worth naming, not guessing past.
    ``body`` is the file's own characters for the lines it covers (the chunker
    copies line-aligned slices joined by ``\\n``), so this costs a slice and no
    read.
    """
    if line < start_line:
        return None
    offset = line - start_line
    lines = rust_lines(body)
    if offset >= len(lines):
        if err is not None:
            err.write(
                f"warning: quote: line {line} is outside chunk starting at "
                f"{start_line} ({len(lines)} body lines) — emitting quote=null\n"
            )
        return None
    raw = lines[offset]
    # Python slicing counts CHARS, so this can never land mid-UTF-8.
    return raw[:QUOTE_MAX], len(raw) > QUOTE_MAX


def find_ci(hay: str, needle: str) -> int | None:
    """Case-insensitive substring search returning a BYTE offset valid in ``hay``.

    Char-wise, matching Rust's ``char::to_lowercase`` per char and then comparing
    the flattened stream: lowercasing can change byte lengths, so offsets
    computed against a lowercased copy would not address ``hay``.
    """
    if not needle:
        return None
    wanted = _lower_chars(needle)
    if not wanted:
        return None
    chars = list(hay)
    offsets = _byte_offsets(chars)
    for start in range(len(chars)):
        if _lower_window(chars, start, len(wanted)) == wanted:
            return offsets[start]
    return None


def _lower_chars(text: str) -> list[str]:
    """Flattened per-char lowercase — Rust's ``flat_map(char::to_lowercase)``."""
    return [part for ch in text for part in ch.lower()]


def _lower_window(chars: list[str], start: int, count: int) -> list[str]:
    """First ``count`` chars of the lowercased stream from ``start``."""
    out: list[str] = []
    index = start
    while index < len(chars) and len(out) < count:
        out.extend(chars[index].lower())
        index += 1
    return out[:count]


def _byte_offsets(chars: list[str]) -> list[int]:
    """Byte offset of every char in ``chars``, i.e. ``str::char_indices``."""
    offsets: list[int] = []
    offset = 0
    for ch in chars:
        offsets.append(offset)
        offset += len(ch.encode())
    return offsets


def located_snippet(
    body: str,
    start_line: int,
    tokens: list[str],
    locator: Locator,
    *,
    err: TextIO | None = None,
) -> MatchSnippet:
    """One token scan, one window, one line math for both locating constructors.

    ``locator`` is the label claimed when a token IS found. When none is found
    the answer is always ``preview`` — a label can describe a locator, it cannot
    conjure one.
    """
    best: tuple[int, int] | None = None  # (byte offset, token byte length)
    # Longest first, stable: at the same offset the longer token wins, which is
    # the more specific claim. Rust sorts on byte length; so does this.
    for token in sorted(tokens, key=lambda t: len(t.encode()), reverse=True):
        if not token:
            continue
        pos = find_ci(body, token)
        if pos is None:
            continue
        shorter = best is not None and (
            best[0] < pos or (best[0] == pos and best[1] >= len(token.encode()))
        )
        if shorter:
            continue
        best = (pos, len(token.encode()))

    if best is None:
        # A lexical hit whose body does not literally contain a token (porter
        # stems differ from surface forms) degrades to the preview shape.
        return preview_snippet(body, start_line)

    pos = best[0]
    raw = body.encode()
    # Room for one ellipsis; the second can appear too when both ends are cut.
    window = SNIPPET_MAX - 1
    half = window // 2
    start = max(0, pos - half)
    while start > 0 and not _is_boundary(raw, start):
        start -= 1
    end = min(start + window, len(raw))
    while end < len(raw) and not _is_boundary(raw, end):
        end += 1

    text = raw[start:end].decode().replace("\n", " ").replace("\r", " ")
    if start > 0:
        text = ELLIPSIS + text
    if end < len(raw):
        text = text + ELLIPSIS

    line_no = raw[:pos].count(b"\n") + start_line
    quoted = quote_of_line(body, start_line, line_no, err=err)
    quote, quote_truncated = quoted if quoted is not None else (None, False)
    return MatchSnippet(
        line=line_no,
        text=text,
        quote=quote,
        quote_truncated=quote_truncated,
        locator=locator,
    )


def _is_boundary(raw: bytes, offset: int) -> bool:
    """True when ``offset`` starts a UTF-8 sequence (``str::is_char_boundary``)."""
    return offset == 0 or raw[offset] & 0xC0 != 0x80
