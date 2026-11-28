"""Heading breadcrumbs for `EGR_CONTEXT=breadcrumb` / `breadcrumb+path`.

A chunk cut from the middle of `docs/INSTALL.md` carries no idea which section it
belongs to; the static embedder sees prose and the judge sees 110 words of it.
This module recovers the ATX heading path above a chunk (or the section for
`.toml`/`.ini`/`.yaml`) and renders it in the format vendored at
`.slim/clonedeps/repos/Nugine_astchunk/src/formatter/contextual.rs`:

    '''
    docs/INSTALL.md
    Install
        From source
    '''
    <body>

One line per level, four spaces per level, fenced in `'''`. The fence and indent
are the reference format; the `#` markers are dropped from each heading because
they are markup, not content, and would spend one token per level in every chunk
(the 110-word judge slice pays that budget).

Fences are TRACKED, not hoped for: a `# comment` inside a ``` block is code, and
treating it as a heading is the defect this walker exists to avoid. ATX only
(`#`-prefixed); setext underlines are not read.

Only files whose suffix says markdown or sectioned config get a breadcrumb; every
other file (and every chunk with no heading above it) returns the empty path, so
the builder is the identity there. Callers therefore pay one line scan per file
and nothing else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Fence and indent from `ContextualFormatter::build_contextual_text`.
FENCE = "'''"
INDENT = "    "
#: A heading line longer than this is cut on a word boundary. Every level is
#: repeated in every chunk under it, and the judge slice is 110 words.
HEADING_MAX = 120

ATX = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*$")
ATX_CLOSE = re.compile(r"[ \t]+#+[ \t]*$")
FENCE_OPEN = re.compile(r"^ {0,3}(`{3,}|~{3,})")
TOML_SECTION = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
INI_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")
YAML_TOP_KEY = re.compile(r"^([A-Za-z_$][\w$.\-]*)\s*:(?:\s|$)")

MARKDOWN_SUFFIXES = (".md", ".markdown", ".mdown", ".mkd")
TOML_SUFFIXES = (".toml",)
INI_SUFFIXES = (".ini", ".cfg", ".conf")
YAML_SUFFIXES = (".yaml", ".yml")


@dataclass(frozen=True, slots=True)
class HeadingMap:
    """`(line, level, title)` marks for one file, queried per chunk.

    Kept as marks rather than a per-line array: a file costs O(headings) to scan
    and O(headings) per chunk to resolve, and nothing proportional to the file's
    line count is retained (AGENTS.md residency rule applied to the walk).
    """

    marks: tuple[tuple[int, int, str], ...] = ()

    def at(self, line: int) -> tuple[str, ...]:
        """The heading path ABOVE 1-based `line`, outermost first.

        A heading ON the chunk's first line is not repeated: the body already
        starts with it, and `block()` also dedupes the overlap case.
        """
        stack: list[tuple[int, str]] = []
        for mark_line, level, title in self.marks:
            if mark_line >= line:
                break
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        return tuple(title for _level, title in stack)


#: Identity for non-markdown files and for the unset knob: no scan, no marks.
NO_HEADINGS = HeadingMap()


def _markdown_marks(text: str) -> list[tuple[int, int, str]]:
    """ATX headings outside fenced code blocks."""
    marks: list[tuple[int, int, str]] = []
    fence: str | None = None
    for n, line in enumerate(text.split("\n"), 1):
        if fence is not None:
            stripped = line.strip()
            if (
                stripped
                and len(stripped) >= len(fence)
                and set(stripped) == {fence[0]}
            ):
                fence = None
            continue
        opening = FENCE_OPEN.match(line)
        if opening is not None:
            fence = opening.group(1)
            continue
        heading = ATX.match(line)
        if heading is None:
            continue
        title = ATX_CLOSE.sub("", heading.group(2)).strip()
        if title:
            marks.append((n, len(heading.group(1)), title[:HEADING_MAX].strip()))
    return marks


def _toml_marks(text: str) -> list[tuple[int, int, str]]:
    """`[a.b]` tables as a two-level path; quoted keys lose their quotes."""
    marks: list[tuple[int, int, str]] = []
    for n, line in enumerate(text.split("\n"), 1):
        found = TOML_SECTION.match(line)
        if found is None:
            continue
        parts = [p.strip().strip("\"'") for p in found.group(1).split(".")]
        for depth, part in enumerate((p for p in parts if p), 1):
            marks.append((n, depth, part[:HEADING_MAX]))
    return marks


def _ini_marks(text: str) -> list[tuple[int, int, str]]:
    """One level per `[section]`; INI has no nesting, so the latest wins."""
    marks: list[tuple[int, int, str]] = []
    for n, line in enumerate(text.split("\n"), 1):
        found = INI_SECTION.match(line)
        if found is not None:
            marks.append((n, 1, found.group(1).strip()[:HEADING_MAX]))
    return marks


def _yaml_marks(text: str) -> list[tuple[int, int, str]]:
    """Top-level mapping keys (column 0); `- item` and `---` are not keys.

    A block scalar's content is indented, so a column-0 match here is a real key
    for every shape `quick` reads.
    """
    marks: list[tuple[int, int, str]] = []
    for n, line in enumerate(text.split("\n"), 1):
        if not line or line[0] in " \t#-":
            continue
        found = YAML_TOP_KEY.match(line)
        if found is not None:
            marks.append((n, 1, found.group(1)[:HEADING_MAX]))
    return marks


def breadcrumb_for(path: str, text: str) -> HeadingMap:
    """The heading map for one file, by suffix; `NO_HEADINGS` otherwise."""
    lower = path.lower()
    if lower.endswith(MARKDOWN_SUFFIXES):
        return HeadingMap(tuple(_markdown_marks(text)))
    if lower.endswith(TOML_SUFFIXES):
        return HeadingMap(tuple(_toml_marks(text)))
    if lower.endswith(INI_SUFFIXES):
        return HeadingMap(tuple(_ini_marks(text)))
    if lower.endswith(YAML_SUFFIXES):
        return HeadingMap(tuple(_yaml_marks(text)))
    return NO_HEADINGS


def _normalise(line: str) -> str:
    return line.strip().lstrip("#").strip()


def _first_content_line(body: str) -> str:
    for line in body.split("\n"):
        if line.strip():
            return line
    return ""


def block(headings: tuple[str, ...], path_line: str | None, body: str) -> str:
    """The fenced header, or `""` when there is nothing to prepend.

    Dedupe: a chunk that already starts with the innermost heading does not get
    it repeated (`EGR_CHUNK_OVERLAP_LINES` can put the heading line in the body
    while the walker still sees it above the chunk's start line).
    """
    levels = list(headings)
    if levels and body:
        first = _first_content_line(body)
        if first and _normalise(first) == _normalise(levels[-1]):
            levels.pop()
    if not levels and not path_line:
        return ""
    lines = [FENCE]
    if path_line:
        lines.append(path_line)
    lines.extend(INDENT * i + title for i, title in enumerate(levels))
    lines.append(FENCE)
    return "\n".join(lines) + "\n"


__all__ = ["FENCE", "HeadingMap", "NO_HEADINGS", "breadcrumb_for", "block"]
