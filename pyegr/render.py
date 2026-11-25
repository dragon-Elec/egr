"""Hit rendering shared by ``search`` and ``quick``.

The contract has two confusing line numbers and three locator states; this
module is the single place that keeps them apart:

* ``line`` / ``line_end`` are the **chunk's** source span. ``line`` is the
  chunk start and can sit ~120 lines from the text that matched.
* ``match.line`` is the exact line a snippet was located on (absolute in the
  file). ``match.quote`` is that line byte-for-byte, capped at 200 chars;
  ``match.text`` is a *rendering* (re-centred window, newlines flattened,
  ``…`` elisions) and must never be quoted as source.

The detail ladder is ``paths`` → ``snippet`` → ``full``. Rendering takes the
oracle-shaped JSON document (``results[]`` with ``match`` or ``body`` already
computed) rather than re-running a pipeline: the hit renderer is a pure
function of that document, which is what makes byte-for-byte parity testable
without a model or an index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import InvalidValueError, RenderError

DETAILS: tuple[str, ...] = ("paths", "snippet", "full")
LOCATORS: tuple[str, ...] = ("term", "occurrence", "preview")
STALE_STATES: tuple[str, ...] = ("fresh", "changed", "deleted", "unknown")

#: Documented role of the two line numbers, kept here so a caller reads one
#: sentence instead of re-deriving it from a fixture.
LINE_NOTE = (
    "`line`/`line_end` are the chunk's source span (`line` is the chunk start); "
    "`match.line` is the located line inside that span."
)


def parse_detail(value: str) -> str:
    """Validate a ``--detail`` value (usage class: the caller exits 2)."""
    if value in DETAILS:
        return value
    raise InvalidValueError(f"--detail must be paths, snippet or full (got '{value}')")


@dataclass(frozen=True, slots=True)
class Match:
    """One located (or previewed) line for a hit."""

    line: int
    text: str
    locator: str
    quote: str | None
    quote_truncated: bool

    @property
    def synthetic(self) -> bool:
        """The pre-0.9 flag, derived: preview is not a locator."""
        return self.locator == "preview"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Match:
        locator = raw.get("locator")
        if locator not in LOCATORS:
            raise RenderError(f"match.locator must be one of {LOCATORS}, got {locator!r}")
        quote = raw.get("quote")
        if quote is not None and not isinstance(quote, str):
            raise RenderError(f"match.quote must be a string or null, got {type(quote).__name__}")
        match = cls(
            line=_int(raw, "line"),
            text=_str(raw, "text"),
            locator=locator,
            quote=quote,
            quote_truncated=bool(raw.get("quote_truncated", False)),
        )
        # `synthetic` is derived on the Rust side; a wire value that disagrees
        # means two renderers would print different tags, so refuse it.
        if "synthetic" in raw and bool(raw["synthetic"]) != match.synthetic:
            raise RenderError(
                "match.synthetic contradicts match.locator "
                f"({raw['synthetic']!r} vs {locator!r})"
            )
        if match.synthetic and match.quote is not None:
            raise RenderError("a preview match must not carry a quote (there is no honest line)")
        return match


@dataclass(frozen=True, slots=True)
class Hit:
    """One rendered result row (search or quick shape)."""

    rank: int
    path: str
    line: int
    line_end: int
    rrf: float
    cosine: float | None = None
    bm25: float | None = None
    stale: str | None = None
    indexed_mtime: int | None = None
    cosine_source: str | None = None
    match: Match | None = None
    body: str | None = None

    @property
    def chunk_start(self) -> int:
        """The chunk start line — *not* ``match.line``."""
        return self.line

    @property
    def located_line(self) -> int | None:
        return self.match.line if self.match is not None else None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Hit:
        stale = raw.get("stale")
        if stale is not None and stale not in STALE_STATES:
            raise RenderError(f"stale must be one of {STALE_STATES}, got {stale!r}")
        raw_match = raw.get("match")
        body = raw.get("body")
        return cls(
            rank=_int(raw, "rank"),
            path=_str(raw, "path"),
            line=_int(raw, "line"),
            line_end=_int(raw, "line_end"),
            rrf=_float(raw, "rrf"),
            cosine=_opt_float(raw.get("cosine")),
            bm25=_opt_float(raw.get("bm25")),
            stale=stale,
            indexed_mtime=_opt_int(raw.get("indexed_mtime")),
            cosine_source=raw.get("cosine_source"),
            match=Match.from_dict(raw_match) if isinstance(raw_match, dict) else None,
            body=body if isinstance(body, str) else None,
        )


def parse_hits(document: dict[str, Any]) -> list[Hit]:
    """Decode ``results[]`` from an oracle-shaped JSON document."""
    results = document.get("results")
    if not isinstance(results, list):
        raise RenderError("document has no `results` array")
    return [Hit.from_dict(item) for item in results if isinstance(item, dict)]


def rust_lines(text: str) -> list[str]:
    """``str::lines`` semantics: split on ``\\n``, drop a final empty, strip ``\\r``.

    Python's ``splitlines`` also breaks on ``\\v``, ``\\f`` and Unicode
    separators, which would print a different number of body lines than the
    oracle for those bytes.
    """
    if text == "":
        return []
    parts = text.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [part[:-1] if part.endswith("\r") else part for part in parts]


def locator_tag(match: Match) -> str:
    """Human snippet prefix: ``>`` for a real locator, ``~`` for a preview."""
    return "~" if match.synthetic else ">"


def render_search_human(document: dict[str, Any], detail: str) -> str:
    """``egr search`` human output, byte-for-byte against the oracle.

    ``search`` prints the fused ``rrf`` as a narrow score and marks only the
    non-fresh stale verdict (a fresh tag on every row is telemetry, and lives
    in the JSON instead).
    """
    _require_detail(detail)
    hits = parse_hits(document)
    if not hits:
        return "no results\n"
    out: list[str] = []
    for hit in hits:
        if hit.stale is None:
            raise RenderError("search hits must carry `stale`")
        out.append(
            f"{hit.rank:>2}. {hit.rrf:>5.3f} {hit.path}:{hit.line}-{hit.line_end}"
        )
        if hit.stale != "fresh":
            out.append(f"    stale: {hit.stale}")
        if detail == "full":
            out.extend(f"    | {line}" for line in rust_lines(_body(hit))[:12])
        elif detail == "snippet":
            match = _match(hit)
            out.append(f"    {locator_tag(match)} {match.line}: {match.text}")
    return "\n".join(out) + "\n"


def render_quick_human(document: dict[str, Any], detail: str) -> str:
    """``egr quick`` human output, byte-for-byte against the oracle.

    ``quick`` prints the deciding leg's score (a logit under hs1) rather than
    the fused ``rrf``, uses a wider field, and — unlike ``search`` — prints no
    per-hit stale tag.
    """
    _require_detail(detail)
    hits = parse_hits(document)
    if not hits:
        return "no results\n"
    out: list[str] = []
    for hit in hits:
        score = hit.cosine if hit.cosine is not None else 0.0
        out.append(
            f"{hit.rank:>2}. {hit.path}:{hit.line}-{hit.line_end} (score {score:>8.4f})"
        )
        if detail == "full":
            out.extend(f"    | {line}" for line in rust_lines(_body(hit))[:12])
        elif detail == "snippet":
            match = _match(hit)
            out.append(f"    {locator_tag(match)} {match.line}: {match.text}")
    return "\n".join(out) + "\n"


def quoted_source_line(hit: Hit) -> str | None:
    """The verbatim line a hit points at, or ``None`` for a preview.

    This is the field a caller may quote back at a user; ``match.text`` is a
    rendering and may contain ``…`` and flattened newlines.
    """
    return hit.match.quote if hit.match is not None else None


def _require_detail(detail: str) -> None:
    if detail not in DETAILS:
        raise InvalidValueError(f"--detail must be paths, snippet or full (got '{detail}')")


def _match(hit: Hit) -> Match:
    if hit.match is None:
        raise RenderError(f"hit rank {hit.rank} has no `match` at --detail snippet")
    return hit.match


def _body(hit: Hit) -> str:
    if hit.body is None:
        raise RenderError(f"hit rank {hit.rank} has no `body` at --detail full")
    return hit.body


def _int(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RenderError(f"hit field {key!r} must be an integer, got {value!r}")
    return value


def _opt_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise RenderError(f"expected an integer or null, got {value!r}")
    return value


def _float(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RenderError(f"hit field {key!r} must be a number, got {value!r}")
    return float(value)


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RenderError(f"expected a number or null, got {value!r}")
    return float(value)


def _str(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise RenderError(f"hit field {key!r} must be a string, got {value!r}")
    return value
