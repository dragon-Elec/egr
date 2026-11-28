"""Pass 2 of `quick`: walk, read, chunk, and attach the `EGR_HEADER` chain.

Split out of `pyegr/quick_run.py` when the header wiring pushed that file over
the 35,840 B cap. One concern: producing the chunk list both retrieval legs and
the judge address by index.

The tree is parsed ONCE per file and each chunk's chain is taken from its start
line, so a 900-file corpus pays one parse per file, not one per chunk
(measured 2026-11-28: +225 ms on the CoREB mean). `EGR_HEADER=off` never
imports tree-sitter — `FileScopes.open` is not called — so the shipped path is
unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from . import walk
from .breadcrumb import NO_HEADINGS, breadcrumb_for
from .chunker import chunk
from .quick import QuickChunk
from .symbol_header import FileScopes


class RetainOptions(Protocol):
    """What pass 2 needs of `RunOptions`: whether `.gitignore` is honoured."""

    @property
    def no_ignore(self) -> bool: ...


def retain(
    target: Path,
    opts: RetainOptions,
    header: str = "off",
    *,
    breadcrumbs: bool = False,
) -> tuple[list[QuickChunk], walk.FileStats]:
    """Walk, read, chunk, and count every skip exactly once.

    Two optional enrichments ride here because both need the FILE text and the
    chunk's start line, and both are off by default so the shipped path pays
    neither a parse nor a scan: `EGR_HEADER` (tree-sitter scope chain) and
    `EGR_CONTEXT=breadcrumb*` (heading path above the chunk). Parsing happens
    once per file, not once per chunk.
    """
    stats = walk.FileStats()
    chunks: list[QuickChunk] = []
    for path in walk.collect_files(target, target, stats, opts.no_ignore):
        loaded = walk.indexable(path, stats)
        if loaded is None:
            continue
        text, _meta = loaded
        scopes = FileScopes.open(text, str(path))[0] if header != "off" else None
        imports = header == "symbol+imports"
        heads = breadcrumb_for(str(path), text) if breadcrumbs else NO_HEADINGS
        for c in chunk(text):
            chain = ""
            if scopes is not None:
                chain = scopes.chain(c.start_line, c.text, imports=imports).text
            chunks.append(
                QuickChunk(
                    path=str(path),
                    line=c.start_line,
                    line_end=c.end_line,
                    body=c.text,
                    header=chain,
                    breadcrumb=heads.at(c.start_line),
                )
            )
    return chunks, stats
