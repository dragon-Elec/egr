"""`EGR_CONTEXT`, `EGR_CONTEXT_LEGS` and `EGR_HEADER`: the prefix a `quick` leg may carry.

Three knobs, one builder:

- `EGR_CONTEXT` decides the TEXT: `off` | `path` | `path+title` | `breadcrumb` |
  `breadcrumb+path`.
- `EGR_CONTEXT_LEGS` decides WHICH legs get it: `all` | `static` | `fts` |
  `static+fts` | `judge`.
- `EGR_HEADER` adds the tree-sitter scope chain (`symbol` | `symbol+imports`),
  which rides the two retrieval legs only.

Why the legs are separable: the last rounds measured one mechanism per leg. The
path line moves the static embedding (three CoREB answers entered the union),
while on a chunk whose static rank did not change it moved the hs1 logit the
wrong way. A split arm keeps one effect and drops the other; `all` is the
default and reproduces the un-split behaviour.

One builder (`context_text`) so the static embedder, the FTS5 column and the
judge slice cannot drift. `quick` persists nothing, so no knob here moves an
index digest; `index`/`search` need their own arm.

Extracted from `pyegr/quick.py` when the leg split pushed that file to its 35 KB
cap: the assembly layer re-exports these names, so the public surface of
`pyegr.quick` is unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .breadcrumb import block
from .errors import CommandError

#: `EGR_CONTEXT` -- the text every enabled `quick` leg sees. Unset/`off` is the
#: shipped behaviour and must stay byte-identical.
CONTEXT_ENV = "EGR_CONTEXT"
CONTEXT_MODES = ("off", "path", "path+title", "breadcrumb", "breadcrumb+path")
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

#: Modes whose prefix is the fenced heading block rather than plain path lines.
_BREADCRUMB_MODES = ("breadcrumb", "breadcrumb+path")


def context_mode() -> str:
    """Read `EGR_CONTEXT`. Bad values are usage errors, before the walk."""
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


def _rel_path(path: str, root: str) -> str:
    """ROOT-RELATIVE path, last two components past `CONTEXT_PATH_MAX`.

    Never absolute: a deep checkout (`/media/ray/data/scratch/...`) would spend
    chunk tokens on directories that mean nothing to the query.
    """
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    if len(rel) > CONTEXT_PATH_MAX:
        rel = "/".join(rel.split("/")[-2:])
    return rel


def context_text(
    body: str,
    path: str,
    root: str,
    mode: str,
    header: str = "",
    cap: int | None = None,
    breadcrumb: tuple[str, ...] = (),
) -> str:
    """THE builder for leg input: `body` with the context prefix for `mode`.

    Plain modes emit `[path] [title] [header lines] [body]`; the breadcrumb
    modes emit astchunk's fenced block instead. `off` with no header returns
    `body` itself, so the shipped path is byte-identical.

    `breadcrumb` modes and `EGR_HEADER` are REFUSED together: composing them
    measured worse than either alone on CoREB (115 -> 113 found@10), and a fence
    around only part of the prefix reads as two headers.

    `cap` bounds the COMPOSED text against the chunker's char cap: the header
    spends the same chars the chunker already spent, so the body is clipped
    rather than the total outgrowing the cap (astchunk and code-chunk both
    overflow it; see `bench/stage1/NOTES-refs.md`). If the prefix alone fills
    the cap the header is dropped and the body kept whole.
    """
    if header and mode in _BREADCRUMB_MODES:
        raise CommandError(
            f"EGR_CONTEXT={mode} cannot carry an EGR_HEADER scope chain",
            hint="use EGR_CONTEXT=path+title with EGR_HEADER=symbol, or drop one: "
            "the fenced breadcrumb and the plain scope chain were measured to "
            "interfere (CoREB 115 -> 113 found@10)",
        )

    if mode in _BREADCRUMB_MODES:
        path_line = _rel_path(path, root) if mode == "breadcrumb+path" else None
        prefix = block(breadcrumb, path_line, body)
        if not prefix:
            return body
        if cap is not None and len(prefix) + len(body) > cap:
            return prefix + body[: max(0, cap - len(prefix))]
        return prefix + body

    lines: list[str] = []
    if mode != "off":
        lines.append(_rel_path(path, root))
        if mode == "path+title":
            lines.append(Path(path).stem)
    header_lines = header.split("\n") if header else []
    lines.extend(header_lines)
    if not lines:
        return body
    prefix = "\n".join(lines) + "\n"
    if cap is not None and header_lines and len(prefix) + len(body) > cap:
        room = cap - len(prefix)
        if room <= 0:
            keep = [_rel_path(path, root)] if mode != "off" else []
            return ("\n".join(keep) + "\n" if keep else "") + body
        return prefix + body[:room]
    return prefix + body


@dataclass(frozen=True, slots=True)
class ContextPlan:
    """The two `EGR_CONTEXT` knobs resolved once per run, queried per leg.

    The judge leg is applied to the SLICE (`prefix + slice_words(body, 110)`),
    never to the body before slicing: slicing the prefixed text would let the
    path line spend the 110-word budget. Callers keep that order.
    """

    mode: str
    legs: str

    def enabled(self, leg: str) -> bool:
        """True when `leg` (`static` | `fts` | `judge`) carries the prefix."""
        return self.mode != "off" and leg in _LEG_SETS[self.legs]

    def text(
        self,
        leg: str,
        body: str,
        path: str,
        root: str,
        breadcrumb: tuple[str, ...] = (),
    ) -> str:
        """`body` with the prefix iff `leg` is enabled; the identity otherwise."""
        if not self.enabled(leg):
            return body
        return context_text(body, path, root, self.mode, breadcrumb=breadcrumb)


def context_plan() -> ContextPlan:
    """Read both knobs. A typo in either is a usage error before the walk starts."""
    return ContextPlan(mode=context_mode(), legs=context_legs())


def leg_text(
    plan: ContextPlan,
    leg: str,
    body: str,
    path: str,
    root: str,
    header: str = "",
    cap: int | None = None,
    breadcrumb: tuple[str, ...] = (),
) -> str:
    """One retrieval leg's text: `[path] [title]` iff the leg carries context,
    then `header` (unconditional -- `EGR_HEADER` has its own leg set), then body."""
    mode = plan.mode if plan.enabled(leg) else "off"
    return context_text(body, path, root, mode, header, cap, breadcrumb)


class TextSource(Protocol):
    """What `leg_texts` needs of a chunk: the raw body and its absolute path.

    Read-only properties, because `QuickChunk` is a frozen dataclass and a
    writable-attribute protocol would reject it. The two enrichments are
    OPTIONAL and read structurally (`getattr`): `breadcrumb` (heading path above
    the chunk) and `header` (the `EGR_HEADER` scope chain). A caller that
    supplies `headers=` explicitly need not carry either field.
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

    `headers[i]` is chunk `i`'s `EGR_HEADER` chain; omitting it reads the chain
    off the chunk. Headers ride BOTH retrieval legs only: `EGR_HEADER` has no
    leg knob, because the judge cost is already known and does not need
    re-measuring.
    """
    def chain(i: int) -> str:
        if headers is not None:
            return headers[i] if i < len(headers) else ""
        # `getattr` because the protocol is structural: a caller that supplies
        # `headers=` explicitly need not carry the field at all.
        return getattr(chunks[i], "header", "")

    def crumb(i: int) -> tuple[str, ...]:
        return getattr(chunks[i], "breadcrumb", ())

    static = [
        leg_text(plan, "static", c.body, c.path, root, chain(i), cap, crumb(i))
        for i, c in enumerate(chunks)
    ]
    if plan.enabled("static") == plan.enabled("fts"):
        return static, static
    return static, [
        leg_text(plan, "fts", c.body, c.path, root, chain(i), cap, crumb(i))
        for i, c in enumerate(chunks)
    ]
