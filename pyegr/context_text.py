"""`EGR_CONTEXT` and `EGR_CONTEXT_LEGS`: the prefix a `quick` leg may carry.

`EGR_CONTEXT` decides the TEXT (`off` | `path` | `path+title`) and
`EGR_CONTEXT_LEGS` decides WHICH legs get it (`all` | `static` | `fts` |
`static+fts` | `judge`). Two knobs because the last round measured one
mechanism per leg: the path line shifts FTS5's IDF (every row grows `lib`/`rs`)
and it moves the hs1 logit on a chunk whose static rank did not change. A split
arm can therefore keep one effect and drop the other; `all` is today's
behaviour and the default.

One builder (`context_text`) so the static embedder, the FTS5 column and the
judge slice cannot drift. `quick` persists nothing, so neither knob moves an
index digest; `index`/`search` need their own arm.

Extracted from `pyegr/quick.py` when `EGR_CONTEXT_LEGS` pushed that file to its
35 KB cap: the assembly layer re-exports these names, so the public surface of
`pyegr.quick` is unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .errors import CommandError

#: `EGR_CONTEXT` -- the text every enabled `quick` leg sees. Unset/`off` is the
#: shipped behaviour and must stay byte-identical.
CONTEXT_ENV = "EGR_CONTEXT"
CONTEXT_MODES = ("off", "path", "path+title")
#: `EGR_CONTEXT_LEGS` -- which legs take the prefix when `EGR_CONTEXT` is not
#: `off`. `all` is the default and reproduces the shipped arm exactly.
CONTEXT_LEGS_ENV = "EGR_CONTEXT_LEGS"
CONTEXT_LEGS_MODES = ("all", "static", "fts", "static+fts", "judge")
#: Above this many characters the path line keeps only its last two components
#: (`a/b/very/deep/file.rs` -> `deep/file.rs`). 60 is where a deep tree's
#: directories start spending the judge's 110-word slice on themselves.
CONTEXT_PATH_MAX = 60

#: Which legs each `EGR_CONTEXT_LEGS` value enables. `all` is every leg, so the
#: unset path is byte-identical to the pre-split behaviour.
_LEG_SETS: dict[str, frozenset[str]] = {
    "all": frozenset(("static", "fts", "judge")),
    "static": frozenset(("static",)),
    "fts": frozenset(("fts",)),
    "static+fts": frozenset(("static", "fts")),
    "judge": frozenset(("judge",)),
}


def context_mode() -> str:
    """Read `EGR_CONTEXT`: `off` | `path` | `path+title`. Bad values are usage errors."""
    raw = os.environ.get(CONTEXT_ENV, "").strip()
    if not raw:
        return "off"
    if raw not in CONTEXT_MODES:
        raise CommandError(
            f"{CONTEXT_ENV} must be one of {', '.join(CONTEXT_MODES)}, got {raw!r}",
            hint="leave it unset for today's output, or set EGR_CONTEXT=path "
            "(or path+title) to prepend that line to the static, FTS and judge text",
        )
    return raw


def context_legs() -> str:
    """Read `EGR_CONTEXT_LEGS`: `all` (default) | `static` | `fts` | `static+fts` | `judge`."""
    raw = os.environ.get(CONTEXT_LEGS_ENV, "").strip()
    if not raw:
        return "all"
    if raw not in CONTEXT_LEGS_MODES:
        raise CommandError(
            f"{CONTEXT_LEGS_ENV} must be one of {', '.join(CONTEXT_LEGS_MODES)}, "
            f"got {raw!r}",
            hint="leave it unset (every leg, today's behaviour) or name the legs "
            "that should carry EGR_CONTEXT, e.g. static+fts to keep the judge raw",
        )
    return raw


def _context_lines(path: str, root: str, mode: str) -> list[str]:
    """The `EGR_CONTEXT` prefix lines for one file, `[]` for `off`.

    ROOT-RELATIVE, never absolute (a deep checkout would spend chunk tokens on
    `/media/ray/data/scratch/...`). A path over `CONTEXT_PATH_MAX` keeps its
    last two components.
    """
    if mode == "off":
        return []
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    if len(rel) > CONTEXT_PATH_MAX:
        rel = "/".join(rel.split("/")[-2:])
    lines = [rel]
    if mode == "path+title":
        lines.append(Path(path).stem)
    return lines


def context_text(
    body: str,
    path: str,
    root: str,
    mode: str,
    header: str = "",
    cap: int | None = None,
) -> str:
    """THE builder for leg input: `body` with the context prefix for `mode`.

    One function so the static embedder, the FTS5 rows and the judge slice
    cannot drift. Order is `[path] [title] [header lines] [body]`: the
    `EGR_HEADER` scope chain goes inside the same prefix so a leg cannot carry
    one and not the other. `off` with no header returns `body` itself, so the
    shipped path is byte-identical.

    `cap` bounds the COMPOSED text against the chunker's char cap: the header
    spends the same 2000 chars the chunker already spent, so the body is
    clipped rather than the total outgrowing the cap (astchunk and code-chunk
    both overflow it; see `bench/stage1/NOTES-refs.md`). If the prefix alone
    fills the cap the header is dropped and the body kept whole.
    """
    lines = _context_lines(path, root, mode)
    header_lines = header.split("\n") if header else []
    lines.extend(header_lines)
    if not lines:
        return body
    prefix = "\n".join(lines) + "\n"
    if cap is not None and header_lines and len(prefix) + len(body) > cap:
        room = cap - len(prefix)
        if room <= 0:
            keep = _context_lines(path, root, mode)
            return ("\n".join(keep) + "\n" if keep else "") + body
        return prefix + body[:room]
    return prefix + body


@dataclass(frozen=True, slots=True)
class ContextPlan:
    """The two knobs resolved once per run, queried per leg.

    The judge leg is applied to the SLICE (`prefix + slice_words(body, 110)`),
    never to the body before slicing: slicing the prefixed text would let the
    path line spend the 110-word budget. Callers keep that order.
    """

    mode: str
    legs: str

    def enabled(self, leg: str) -> bool:
        """True when `leg` (`static` | `fts` | `judge`) carries the prefix."""
        return self.mode != "off" and leg in _LEG_SETS[self.legs]

    def text(self, leg: str, body: str, path: str, root: str) -> str:
        """`body` with the EGR_CONTEXT prefix iff `leg` is enabled.

        The judge calls this for its SLICE; `EGR_HEADER` never rides here, so a
        header line cannot spend the judge's 110-word budget.
        """
        return context_text(body, path, root, self.mode) if self.enabled(leg) else body


def leg_text(plan: ContextPlan, leg: str, body: str, path: str, root: str,
             header: str = "", cap: int | None = None) -> str:
    """One retrieval leg's text: `[path] [title]` iff the leg carries context,
    then `header` (unconditional — `EGR_HEADER` has its own leg set), then body."""
    mode = plan.mode if plan.enabled(leg) else "off"
    return context_text(body, path, root, mode, header, cap)


def context_plan() -> ContextPlan:
    """Read both knobs. A typo in either is a usage error before the walk starts."""
    return ContextPlan(mode=context_mode(), legs=context_legs())


class TextSource(Protocol):
    """What `leg_texts` needs of a chunk: the raw body and its absolute path.

    Read-only properties, because `QuickChunk` is a frozen dataclass and a
    writable-attribute protocol would reject it.
    """

    @property
    def body(self) -> str: ...

    @property
    def path(self) -> str: ...


def leg_texts(
    plan: ContextPlan,
    chunks: Sequence[TextSource],
    root: str,
    headers: Sequence[str] | None = None,
    cap: int | None = None,
) -> tuple[list[str], list[str]]:
    """The static and FTS5 inputs, built once, in leg order.

    One list object when both retrieval legs carry the prefix (or both do not),
    so the two legs cannot disagree and the corpus is not held twice. The judge
    is NOT built here: its input is a slice, and prefixing before slicing would
    let the path line spend the 110-word budget (`prefix + slice_words(body)`).

    `headers[i]` is chunk `i`'s `EGR_HEADER` chain (empty when the knob is off).
    Headers ride BOTH retrieval legs only: `EGR_HEADER` has no leg knob, because
    the judge cost is already known from E1.1 and does not need re-measuring.
    """
    have_header = bool(headers) and any(headers)
    static = [
        leg_text(plan, "static", c.body, c.path, root,
                 headers[i] if have_header and headers else "", cap)
        for i, c in enumerate(chunks)
    ]
    if plan.enabled("static") == plan.enabled("fts"):
        return static, static
    return static, [
        leg_text(plan, "fts", c.body, c.path, root,
                 headers[i] if have_header and headers else "", cap)
        for i, c in enumerate(chunks)
    ]
