"""Is a citation still true? One ``stat`` per cited file, against the index's record.

Port of ``src/freshness.rs``. The index stamps every chunk row with the file's
``mtime`` (whole unix seconds) and ``size`` from the same ``metadata()`` call the
chunker read the bytes with, so a hit can disclose how old it is without
re-indexing: ``stale`` is ``fresh`` / ``changed`` / ``deleted`` / ``unknown``
and ``indexed_mtime`` travels beside it.

Three rules carry the meaning, and each is a deliberate refusal:

1. **mtime is compared in whole seconds.** The index stores
   ``duration_since(UNIX_EPOCH).as_secs()``; the live file carries nanoseconds.
   Full-precision comparison would report ``changed`` for every file indexed
   between two sub-second writes — a false alarm on the field that must not cry
   wolf.
2. **``unknown`` is a first-class answer.** A stat that fails for any reason
   other than absence (EACCES on a parent, EIO, ELOOP) says nothing about
   whether the citation is right. ``fresh`` there would be a claim we cannot
   back, so the reason is named on stderr and the verdict is ``unknown``.
3. **A stat cannot see content.** Same size, same second, different bytes reads
   ``fresh``. Verifying content would mean reading every hit, the cost this
   feature exists to avoid; the contract is "the file looks the way it looked
   when we indexed it", strictly weaker than "the bytes are equal".
"""

from __future__ import annotations

import errno
import os
from dataclasses import dataclass
from enum import Enum
from typing import TextIO

FRESH = "fresh"
CHANGED = "changed"
DELETED = "deleted"
UNKNOWN = "unknown"

#: Every value the wire's ``stale`` key may take.
STALE_STATES: tuple[str, str, str, str] = (FRESH, CHANGED, DELETED, UNKNOWN)

_NS_PER_S = 1_000_000_000


@dataclass(frozen=True, slots=True)
class Freshness:
    """One citation's verdict plus the DB value it was judged against."""

    stale: str
    #: Unix seconds as recorded by the index. Emitted even when the verdict is
    #: ``deleted``/``unknown`` — "when we looked" is useful precisely then.
    indexed_mtime: int


@dataclass(frozen=True, slots=True)
class _LiveStat:
    mtime: int
    size: int


class _Absent(Enum):
    """The two answers a stat can give that are not a ``_LiveStat``."""

    GONE = "gone"
    UNKNOWN = "unknown"


def definitely_absent(exc: OSError) -> bool:
    """True when the path is definitively gone, as opposed to merely unreadable.

    Same two-error rule as ``store.chunks.is_indexed_file``: ``ENOENT`` is
    absence, and ``ENOTDIR`` means a parent component became a file, so the
    stored path cannot exist. Everything else is not evidence of absence.
    """
    return exc.errno in (errno.ENOENT, errno.ENOTDIR)


def live_stat(path: str, *, err: TextIO | None = None) -> _LiveStat | _Absent:
    """One ``stat``, with the gone-vs-unknown split made here.

    This is the only place the error kind is still available, which is why the
    split lives below the verdict rather than inside it.
    """
    try:
        st = os.stat(path)
    except OSError as exc:
        if definitely_absent(exc):
            return _Absent.GONE
        _warn(err, f"warning: {path}: stat failed ({exc}) — reporting stale=unknown\n")
        return _Absent.UNKNOWN

    ns = st.st_mtime_ns
    if ns < 0:
        # Pre-1970 mtime: the index stores unix seconds too, so it cannot match
        # anyway. Name it and compare on 0 rather than silently reporting a
        # stale claim. (``os.stat`` gives no second failure arm here, unlike
        # ``metadata().modified()`` in Rust.)
        _warn(
            err,
            f"warning: {path}: mtime is before the unix epoch "
            f"(st_mtime_ns={ns}) — comparing as 0, freshness may read 'changed'\n",
        )
        mtime = 0
    else:
        mtime = ns // _NS_PER_S
    return _LiveStat(mtime=mtime, size=st.st_size)


def verdict(live: _LiveStat | _Absent, indexed_mtime: int, indexed_size: int) -> str:
    """Map one live stat onto the wire vocabulary. Never claims more than it saw."""
    match live:
        case _LiveStat(mtime=m, size=s) if m == indexed_mtime and s == indexed_size:
            return FRESH
        case _LiveStat():
            return CHANGED
        case _Absent.GONE:
            return DELETED
        case _Absent.UNKNOWN:
            return UNKNOWN


class StatCache:
    """Per-run stat memo, keyed by path.

    ``--per-file 3`` means one file can occupy three ranks, and a stat per ROW
    would triple the syscalls for one answer. Chunks of one file all carry that
    file's mtime/size, so the live stat is what is shared, not the verdict:
    keying on the path is exact. One verdict per path per run is therefore the
    definition, not an optimisation artifact.
    """

    __slots__ = ("_seen",)

    def __init__(self) -> None:
        self._seen: dict[str, _LiveStat | _Absent] = {}

    def check(
        self,
        path: str,
        indexed_mtime: int,
        indexed_size: int,
        *,
        err: TextIO | None = None,
    ) -> Freshness:
        """Verdict for one citation. Never raises: a failed stat is ``unknown``."""
        live = self._seen.get(path)
        if live is None:
            live = live_stat(path, err=err)
            self._seen[path] = live
        return Freshness(
            stale=verdict(live, indexed_mtime, indexed_size),
            indexed_mtime=indexed_mtime,
        )


def freshness_for(
    path: str, indexed_mtime: int, indexed_size: int, *, err: TextIO | None = None
) -> Freshness:
    """One uncached verdict, for callers with a single citation (``verify``)."""
    return StatCache().check(path, indexed_mtime, indexed_size, err=err)


def _warn(err: TextIO | None, message: str) -> None:
    if err is not None:
        err.write(message)
