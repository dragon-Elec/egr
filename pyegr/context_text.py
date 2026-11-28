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

from .breadcrumb import block
from .errors import CommandError

#: `EGR_CONTEXT` -- the text every enabled `quick` leg sees. Unset/`off` is the
#: shipped behaviour and must stay byte-identical.
CONTEXT_ENV = "EGR_CONTEXT"
CONTEXT_MODES = (
    "off",
    "path",
    "path+title",
    "breadcrumb",
    "breadcrumb+path",
    "dummy",
)
#: `EGR_CONTEXT=dummy`: one fixed line, the same for every chunk, carrying no
#: file's path or title. Sized and shaped like the real prefix on purpose (19
#: potion tokens against `path+title`'s 22-24 on CoREB) so the arm asks "does ANY
#: constant prefix of this size reproduce the rescues", not "does a one-token
#: nudge". A control, never a shipped mode.
DUMMY_CONTEXT = (
    "context/context_context_000000_00000/context_context_000000_00000.context"
)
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


def context_text(
    body: str,
    path: str,
    root: str,
    mode: str,
    breadcrumb: tuple[str, ...] = (),
) -> str:
    """THE builder for leg input: `body` with the context prefix for `mode`.

    One function so the static embedder, the FTS5 rows and the judge slice
    cannot drift. The prefix is the ROOT-RELATIVE path, never the absolute one
    (a deep checkout would spend chunk tokens on `/media/ray/data/scratch/...`).
    `off` returns `body` itself, so the shipped path is byte-identical.

    `breadcrumb*` modes need the heading path ABOVE the chunk, which only the
    walker knows; a caller that omits it gets the path line alone (or the empty
    header, for bare `breadcrumb`), never a guess.
    """
    if mode == "off":
        return body
    if mode == "dummy":
        return DUMMY_CONTEXT + "\n" + body
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    if len(rel) > CONTEXT_PATH_MAX:
        rel = "/".join(rel.split("/")[-2:])
    if mode in ("breadcrumb", "breadcrumb+path"):
        path_line = rel if mode == "breadcrumb+path" else None
        return block(breadcrumb, path_line, body) + body
    lines = [rel]
    if mode == "path+title":
        lines.append(Path(path).stem)
    return "\n".join(lines) + "\n" + body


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
        return context_text(body, path, root, self.mode, breadcrumb)


def context_plan() -> ContextPlan:
    """Read both knobs. A typo in either is a usage error before the walk starts."""
    return ContextPlan(mode=context_mode(), legs=context_legs())


class TextSource(Protocol):
    """What `leg_texts` needs of a chunk: the raw body and its absolute path.

    Read-only properties, because `QuickChunk` is a frozen dataclass and a
    writable-attribute protocol would reject it. `breadcrumb` is the heading
    path above the chunk, empty for a file whose suffix carries no headings.
    """

    @property
    def body(self) -> str: ...

    @property
    def path(self) -> str: ...

    @property
    def breadcrumb(self) -> tuple[str, ...]: ...


def leg_texts(
    plan: ContextPlan, chunks: Sequence[TextSource], root: str
) -> tuple[list[str], list[str]]:
    """The static and FTS5 inputs, built once, in leg order.

    One list object when both retrieval legs carry the prefix (or both do not),
    so the two legs cannot disagree and the corpus is not held twice. The judge
    is NOT built here: its input is a slice, and prefixing before slicing would
    let the path line spend the 110-word budget (`prefix + slice_words(body)`).
    """
    static = [plan.text("static", c.body, c.path, root, c.breadcrumb) for c in chunks]
    if plan.enabled("static") == plan.enabled("fts"):
        return static, static
    return static, [plan.text("fts", c.body, c.path, root, c.breadcrumb) for c in chunks]
