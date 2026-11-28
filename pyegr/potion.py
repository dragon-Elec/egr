"""`quick`'s static filter, in this process: potion-code-16m's table gather.

`quick`'s stage 1 is model2vec, not a transformer: gather the token rows,
dequantize `(q - 126) * 0.04673713`, mean over the REAL tokens, L2-normalize —
the graph is `Gather -> DequantizeLinear -> Mul(mask) -> ReduceSum -> Div ->
ReduceL2 -> Div` and its output is already pooled (`crates/egr-core/src/potion.rs`).

Rust runs that graph inside `egr`, which links ort. `pyegr` has no ort, and
`--no-daemon` promises no socket, so the same arithmetic runs here. The table
and the tokenizer are not new reads: `pyegr/locator.py` already parses this
artifact for `--locator`, with the dequant constants pinned to the shipped
values, so a drifted export is refused by the same code in both callers.

**Parity, stated rather than assumed.** ORT's `ReduceSum` accumulates over the
token axis in f32; numpy sums in float64 and casts once, which is closer to the
exact sum than either. The residual is ~1e-9 relative on the mean, i.e. ~1e-9 on
a cosine printed at 4 decimals, so a printed value can only move at an exact
rounding midpoint. That is the same class as the known `float_precision` note in
the port's CoREB run, and the ranking gate is the one that matters.

Cost, measured on this box 2026-11-26: **0.27 ms/chunk** over `probe/corpus`
(50 chunks, 14 ms) and **0.67 ms/chunk** over `pyegr/` (221 chunks, 148 ms),
plus **57-150 ms** to read the 16 MB artifact and the tokenizer. That is 2-4x
the ORT gather's 0.16 ms/chunk, so 900 chunks of the `pyegr/` shape cost ~0.6 s
instead of ~0.14 s — still a small fraction of the judge's 5 s cold load, and
paid only when `--no-daemon` asks for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from . import locator
from .errors import CommandError
from .wire import EmbedKind, EmbedReply

if TYPE_CHECKING:
    # `tokenizers` is imported lazily by `locator.load_tokenizer` so a box
    # without it gets a named refusal instead of an ImportError at startup.
    from tokenizers import Tokenizer

#: The static filter's registry prefix. `quick` is its only consumer.
POTION_PREFIX = "potion-code-16m-v2"
#: Fixed by the graph (`embeddings` output width).
POTION_DIM = 256


class LocalStaticEmbedder:
    """The `EmbedTransport` shape `quick`'s static leg needs, over the table.

    Same call signature as :meth:`pyegr.daemon.Daemon.embed` so `_static_scores`
    does not know which arm it is driving. `truncated` is always 0: potion has
    no token cap, which `potion.rs` states as an invariant of the model.
    """

    def __init__(
        self,
        table: locator.MaxSimTable,
        tokenizer: Tokenizer,
        *,
        model_id: str = POTION_PREFIX,
    ) -> None:
        self._table = table
        self._tokenizer = tokenizer
        #: No daemon advertised an identity, so this is the registry name. It is
        #: never used as an index key: `quick` writes no vectors.
        self.model_id = model_id
        self.dim = int(table.raw.shape[1])

    @staticmethod
    def load(directory: Path | None = None) -> tuple[locator.MaxSimTable, "Tokenizer"]:
        """Load the artifact, refusing by name when it is not staged.

        Split out of `open` so `EGR_STATIC_IDF` can build a weighting embedder
        over the SAME table and tokenizer instead of parsing the 16 MB export
        twice or duplicating this refusal.
        """
        base = directory if directory is not None else locator.default_potion_dir()
        for name in ("model_int8.onnx", "tok_onnx.json"):
            if not (base / name).is_file():
                raise CommandError(
                    f"--no-daemon needs the potion static filter at {base} — "
                    f"{base / name} is missing",
                    hint="stage models/potion/ (model_int8.onnx + tok_onnx.json), or drop "
                    "--no-daemon so a daemon serves the static leg",
                )
        table = locator.MaxSimTable.open(base / "model_int8.onnx")
        tokenizer = locator.load_tokenizer(base / "tok_onnx.json")
        return table, tokenizer

    @classmethod
    def open(cls, directory: Path | None = None) -> "LocalStaticEmbedder":
        """Load the artifact, refusing by name when it is not staged."""
        table, tokenizer = cls.load(directory)
        return cls(table, tokenizer)

    def token_ids(self, text: str) -> npt.NDArray[np.int64]:
        """The artifact's token ids for one text, with the range guard.

        An id past the table means the tokenizer and the weights are not the
        same artifact. Zeroing it (what `MaxSimTable.rows` does for the locator,
        where a stray id only spoils one window) would make every `quick` score
        quietly wrong instead.
        """
        ids = np.asarray(
            self._tokenizer.encode(text, add_special_tokens=False).ids,
            dtype=np.int64,
        )
        if ids.size and int(ids.max()) >= self._table.raw.shape[0]:
            raise CommandError(
                f"potion token id {int(ids.max())} is past the {self._table.raw.shape[0]}-row "
                "table — the tokenizer and the weights disagree",
                hint="re-stage models/potion/ from the pinned SHA256SUMS",
            )
        return ids

    def dequantize(self, ids: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
        """Rows for `ids`, dequantized exactly as `DequantizeLinear` does.

        Cast BEFORE the subtract, or u8 - u8 wraps (measured max_abs_diff 0.636
        in the locator's gate).
        """
        vals = self._table.raw[ids].astype(np.float32)
        vals -= self._table.zero
        vals *= self._table.scale
        return vals

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: EmbedKind = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> EmbedReply:
        """N texts → N unit vectors, the graph's pooled output.

        `kind`, `model_id`, `runtime` and `timeout` are accepted because the
        daemon transport takes them; nothing here can act on any of them — one
        model, one runtime, no socket and no cap.
        """
        return EmbedReply(
            vectors=tuple(self._vector(text) for text in texts),
            dim=self.dim,
            truncated=0,
        )

    def _vector(self, text: str) -> tuple[float, ...]:
        """One text's pooled row: mean over real tokens, then L2."""
        # Same tokenization the graph sees: the shipped tokenizer is WordPiece
        # with an empty special-token template (`potion.rs` trap 2), and
        # `load_tokenizer` cleared truncation (`trap 1`).
        ids = self.token_ids(text)
        if ids.size == 0:
            return (0.0,) * self.dim
        vals = self.dequantize(ids)
        # Masked ReduceSum over the token axis, then Div by the REAL token count
        # (padding is absent: one text at a time).
        total = vals.sum(axis=0, dtype=np.float64)
        mean = (total / float(ids.size)).astype(np.float32)
        norm = np.float32(np.sqrt(np.sum(mean * mean, dtype=np.float32)))
        if norm > 0.0:
            mean /= norm
        return tuple(float(x) for x in mean)


__all__ = ["POTION_DIM", "POTION_PREFIX", "LocalStaticEmbedder"]
