"""`EGR_STATIC_IDF`: IDF/SIF weighting of the static leg's token average.

The static filter is model2vec: gather each token's row, mean them, L2-normalise
(`potion.py`). The mean is unweighted, so a token in every chunk (`def`, `{`,
`impl`, `self`) pulls every chunk toward the same point and the corpus's own
vocabulary is what separates them. This module reweights each token before the
average, over the SAME table and tokenizer:

* `idf` -- `log((N + 1) / (df + 1)) + 1` per token, the smooth scikit-learn
  form. `df` counts DOCUMENTS (chunks), not occurrences, so a token repeated
  inside one chunk does not stop being rare.
* `sif` -- `a / (a + p(w))` with `a = 1e-3` and `p(w)` the corpus unigram
  probability (occurrences / total tokens), the smooth-inverse-frequency
  weighting of Arora et al. Not grid-searched: 1e-3 is the published constant.

Both weight the QUERY with the same table the documents use: the score is a
cosine between two weighted means, and reweighting one side only would make the
leg a different function of the query than of the document.

Everything is L2-normalised after pooling, as `potion.py` does, so `idf`/`sif`
change the DIRECTION of the vector, never its scale. `off` delegates to
`LocalStaticEmbedder._vector`, so the shipped arm is the same arithmetic in the
same order (byte-identical output, proven over the 50 probe queries).

Cost, measured 2026-11-28 on `probe/corpus`: one extra tokenise pass per chunk
(~0.1 ms each) and a `dict` over the corpus vocabulary; the 16 MB table and
tokenizer are the same load the `--no-daemon` arm already pays. The shipped arm
never constructs this class.
"""

from __future__ import annotations

import math
import os
from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from . import locator
from .errors import CommandError
from .potion import LocalStaticEmbedder

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tokenizers import Tokenizer

#: The knob. `off` is the shipped behaviour and must stay byte-identical.
STATIC_IDF_ENV = "EGR_STATIC_IDF"
STATIC_IDF_MODES = ("off", "idf", "sif")
#: SIF's smoothing constant, as published. Not a swept parameter.
SIF_A = 1e-3


def static_idf_mode() -> str:
    """Read `EGR_STATIC_IDF`: `off` (default) | `idf` | `sif`. Typo is a usage error."""
    raw = os.environ.get(STATIC_IDF_ENV, "").strip()
    if not raw:
        return "off"
    if raw not in STATIC_IDF_MODES:
        raise CommandError(
            f"{STATIC_IDF_ENV} must be one of {', '.join(STATIC_IDF_MODES)}, got {raw!r}",
            hint="leave it unset (plain mean pooling) or set idf/sif to weight the "
            "static leg's token average by the corpus's document frequency",
        )
    return raw


class StaticIdfEmbedder(LocalStaticEmbedder):
    """The static leg's `EmbedTransport`, pooling token rows with corpus weights.

    Same call shape as `Daemon.embed` / `LocalStaticEmbedder.embed`, so
    `_static_scores` does not know which arm it is driving. The document
    frequency table is built once from the texts this run is about to score --
    the corpus is already in memory, so this adds no walk.
    """

    def __init__(
        self,
        table: locator.MaxSimTable,
        tokenizer: "Tokenizer",
        docs: list[str],
        mode: str,
    ) -> None:
        super().__init__(table, tokenizer)
        self.mode = mode
        self.n_docs = len(docs)
        counts: Counter[int] = Counter()
        df: Counter[int] = Counter()
        if mode != "off":
            for text in docs:
                ids = self.token_ids(text).tolist()
                counts.update(ids)
                df.update(set(ids))
        self._counts = counts
        self._df = df
        self._total = sum(counts.values())

    @classmethod
    def build(cls, docs: list[str], mode: str) -> "StaticIdfEmbedder":
        """Load the potion artifact and build the corpus's weight table."""
        table, tokenizer = LocalStaticEmbedder.load()
        return cls(table, tokenizer, docs, mode)

    def _weight(self, token: int) -> float:
        """The pooling weight for one token id, by mode."""
        if self.mode == "idf":
            return math.log((self.n_docs + 1) / (self._df.get(token, 0) + 1)) + 1.0
        if self.mode == "sif":
            # An unseen token has p(w) = 0 and gets weight 1: SIF's constant is
            # the floor that keeps any single token finite.
            p = self._counts.get(token, 0) / self._total if self._total else 0.0
            return SIF_A / (SIF_A + p)
        return 1.0

    def _vector(self, text: str) -> tuple[float, ...]:
        """Weighted mean of the token rows, then L2 -- the graph's pooled output."""
        if self.mode == "off":
            # Literal delegation: the identity claim is about the arithmetic, not
            # about a weight of 1 reproducing a different summation order.
            return super()._vector(text)
        ids = self.token_ids(text)
        if ids.size == 0:
            return (0.0,) * self.dim
        vals = self.dequantize(ids)
        weights = np.fromiter(
            (self._weight(int(token)) for token in ids),
            dtype=np.float32,
            count=int(ids.size),
        )
        pooled = (vals * weights[:, None]).sum(axis=0, dtype=np.float64)
        # A weighted MEAN (divide by the weights' sum). Cosine is scale-blind, so
        # this cannot move a rank; it keeps the magnitude where the graph's is.
        mean = (pooled / float(weights.sum(dtype=np.float64))).astype(np.float32)
        norm = np.float32(np.sqrt(np.sum(mean * mean, dtype=np.float32)))
        if norm > 0.0:
            mean /= norm
        return tuple(float(x) for x in mean)


__all__ = [
    "SIF_A",
    "STATIC_IDF_ENV",
    "STATIC_IDF_MODES",
    "StaticIdfEmbedder",
    "static_idf_mode",
]
