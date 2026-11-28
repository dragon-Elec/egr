"""The static leg: transport assembly, paged embedding, and the cosine.

Split out of `pyegr/quick_run.py` (which sat 70 B under the 35,840 B cap) so a
Phase-B arm can change how the leg is built without growing the assembly file.
Two concerns live here and nowhere else:

* **which transport** serves the leg (`transport`): the daemon's `Embed`, or, for
  `EGR_STATIC_IDF`, the in-process table gather, because the daemon answers one
  pooled vector and cannot reweight the tokens behind it;
* **how a run scores** with it (`score`): one paged `Embed` per 64 rows, cosine
  against the normalized query, sequential f32 accumulation.

`normalize`/`dot` are the Rust `slice::*` arithmetic (pairwise numpy would move a
printed cosine), and they are re-exported to `quick_run` rather than duplicated,
so the judge and the static leg score on the same code.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

from .daemon import DaemonProtocol
from .errors import CommandError
from .static_idf import StaticIdfEmbedder
from .wire import EmbedKind, EmbedReply

#: `potion::POTION_BATCH_ROWS`: rows per forward. Paging at the DAEMON is what
#: turns 900 chunks into 15 round trips instead of 900.
STATIC_BATCH_ROWS = 64


class EmbedTransport(Protocol):
    """The one daemon call the static leg needs.

    Narrower than `Daemon` so a test can page-count without a socket; `Daemon`
    satisfies it structurally.
    """

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: EmbedKind = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> EmbedReply: ...


def normalize(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Unit-normalize with SEQUENTIAL f32 accumulation (`slice::normalize`)."""
    acc = np.float32(0.0)
    for x in v:
        acc = np.float32(acc + np.float32(x * x))
    norm = np.float32(np.sqrt(acc))
    if norm > 0.0:
        return (v / norm).astype(np.float32, copy=False)
    return v


def dot(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    """`slice::dot`: sequential f32 multiply-accumulate, not a BLAS dot."""
    if a.shape[0] != b.shape[0]:
        raise DaemonProtocol(
            f"vector width mismatch {a.shape[0]} != {b.shape[0]}",
            hint="the daemon answered a mixed-width vector; restart it and retry",
        )
    acc = np.float32(0.0)
    for x, y in zip(a, b):
        acc = np.float32(acc + np.float32(np.float32(x) * np.float32(y)))
    return float(acc)


def transport(mode: str, base: EmbedTransport, texts: list[str]) -> EmbedTransport:
    """The transport the static leg scores with.

    `mode` is `EGR_STATIC_IDF`. `off` returns `base` untouched, so the shipped
    arm is the daemon's own gather; `idf`/`sif` builds the in-process table
    gather over the SAME texts being scored (the frequency table is the corpus's).

    No identity is returned: the daemon's potion id/dim already describe the
    artifact the local gather reads (one 256-dim potion table), so `score`'s
    width check keeps its meaning either way.
    """
    if mode == "off":
        return base
    return StaticIdfEmbedder.build(texts, mode)


def score(
    daemon: EmbedTransport,
    model_id: str,
    dim: int,
    query: str,
    texts: list[str],
) -> list[tuple[int, float]]:
    """Score every chunk, one paged embed request per 64 rows.

    `texts` is already `context_text`-shaped by the caller (one builder, three
    legs); this function must not add its own prefix or the legs drift.
    Returns `(chunk index, cosine)`. The daemon's graph output is already
    L2-normalized, so the score is a dot with the normalized query.
    """
    qrow = daemon.embed([query], kind="query", model_id=model_id, runtime="ort")
    if qrow.truncated:
        raise CommandError(
            f"the static filter cut the query at its token cap "
            f"({qrow.truncated} text) — refusing to rank a shortened query",
            hint="shorten the query, or run the Rust oracle",
        )
    qv = normalize(np.asarray(qrow.vectors[0], dtype=np.float32).reshape(-1))
    scored: list[tuple[int, float]] = []
    for start in range(0, len(texts), STATIC_BATCH_ROWS):
        page = texts[start : start + STATIC_BATCH_ROWS]
        reply = daemon.embed(
            page,
            kind="document",
            model_id=model_id,
            runtime="ort",
        )
        if reply.truncated:
            raise CommandError(
                f"the static filter cut {reply.truncated} chunk(s) at a token "
                f"cap — potion has no cap, so this daemon is misconfigured",
                hint="restart the daemon from the potion-capable binary",
            )
        if reply.dim != dim:
            raise DaemonProtocol(
                f"daemon answered dim {reply.dim}, expected {dim} for {model_id}",
                hint="stop the daemon (`egr serve --stop`) and retry",
            )
        for slot, row in enumerate(reply.vectors):
            v = np.asarray(row, dtype=np.float32).reshape(-1)
            scored.append((start + slot, dot(v, qv)))
    return scored


__all__ = [
    "EmbedTransport",
    "STATIC_BATCH_ROWS",
    "dot",
    "normalize",
    "score",
    "transport",
]
