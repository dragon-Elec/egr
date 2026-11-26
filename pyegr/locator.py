"""Per-token MaxSim window locator over the potion table.

Port of the oracle's ``crates/egr-core/src/quick/locator.rs``. Two pieces:

* the **table reader**: ``model_int8.onnx`` carries a 63,457 x 256 uint8
  initializer (``embedding_quantized``) plus its scale and zero point. The
  shipped potion graph exposes one pooled output, so per-token rows are
  reachable only by walking the protobuf; ``ort`` cannot hand back an
  undeclared tensor.
* the **MaxSim arithmetic**::

      D[j] = normalize((q[j] - 126) * 0.04673713)   # per-token row, L2
      Q[i] = normalize((q[i] - 126) * 0.04673713)   # same table, query side
      score(window) = mean_i max_{j in window} Q[i] . D[j]

  over 32-token windows at a 16-token stride. A chunk shorter than one window
  is one window over the whole chunk, which is what keeps the leg equal-N: one
  score per candidate however long the chunk.

Unknown tokens (WordPiece ``[UNK]``, id 1) are DROPPED before the matrix is
built, as in the oracle: the unk row is a real row of garbage values and would
score as if it meant something.

The dequant constants, table shape and raw-data length are ASSERTED at load
rather than assumed. A re-export with different quantization would move every
window score, and a silent drift there reads as a retrieval regression.

Arithmetic note: the oracle accumulates row norms and the per-window mean with
sequential f32 adds; numpy accumulates pairwise on the same f32 values. The
difference is ~1e-7 relative and can move a printed score in the last places,
which ``bench/coreb/locator_parity.py`` classifies rather than hides. Ranking is
what the arms were measured on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Sequence, TextIO

import numpy as np
import numpy.typing as npt

from .errors import CommandError
from .models_root import models_root
from .quick import QuickChunk

if TYPE_CHECKING:  # pragma: no cover - typing only, tokenizers loads lazily
    from tokenizers import Tokenizer

#: Fixed by the export (the graph's own initializer).
TABLE_ROWS = 63_457
TABLE_DIM = 256
#: Dequant constants, asserted at load (see module docstring).
EXPECTED_SCALE = np.float32(0.04673713)
EXPECTED_ZERO = 126
#: WordPiece `[UNK]`; dropped before scoring.
UNK_ID = 1
#: Window width and stride in TOKENS. 32/16 is the grid every bench lane used,
#: so a probe number and a shipped number describe the same windows.
WINDOW_TOKENS = 32
WINDOW_STRIDE = 16

_NEG_INF = float("-inf")

#: One protobuf field: (field number, wire type, varint value or raw bytes).
_Field = tuple[int, int, int | bytes]


# ---------------------------------------------------------------------------
# Minimal protobuf walk. Only what this module reads; anything else is skipped
# by wire type. Same shape as the oracle's `Fields` / `field_bytes`.
# ---------------------------------------------------------------------------


def _varint(buf: bytes, i: int) -> tuple[int, int] | None:
    """Decode one base-128 varint; ``None`` on a truncated buffer."""
    val = 0
    shift = 0
    n = len(buf)
    while True:
        if i >= n:
            return None
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7
        if shift > 63:
            return None


def _fields(buf: bytes) -> Iterator[_Field]:
    """Iterate one message's fields; stops at the first malformed field.

    Mirroring the oracle's iterator (which returns ``None`` mid-stream) rather
    than raising: a truncated tail costs the fields after it, not the parse.
    """
    i = 0
    n = len(buf)
    while i < n:
        key = _varint(buf, i)
        if key is None:
            return
        keyv, i = key
        fn = keyv >> 3
        wt = keyv & 7
        if wt == 0:
            got = _varint(buf, i)
            if got is None:
                return
            val, i = got
            yield fn, wt, val
        elif wt == 2:
            got = _varint(buf, i)
            if got is None:
                return
            ln, i = got
            end = i + ln
            if end > n:
                return
            payload = buf[i:end]
            i = end
            yield fn, wt, payload
        elif wt in (1, 5):
            end = i + (8 if wt == 1 else 4)
            if end > n:
                return
            payload = buf[i:end]
            i = end
            yield fn, wt, payload
        else:  # groups (3/4) do not appear in the ONNX exports we read
            return


def _field_bytes(buf: bytes, field: int) -> bytes | None:
    """First LENGTH-DELIMITED payload of ``field`` in one message."""
    for fn, wt, val in _fields(buf):
        if fn == field and wt == 2 and isinstance(val, bytes):
            return val
    return None


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MaxSimTable:
    """The uint8 table, held as-read, plus its dequant constants.

    Dequantizing the whole thing to f32 would cost 65 MB for a run that touches
    a few thousand rows; rows are dequantized on use instead (AGENTS.md
    residency rule applied to a table paid for once).
    """

    #: The whole model file, kept alive by ``raw``'s buffer view.
    blob: bytes
    raw: npt.NDArray[np.uint8]
    scale: np.float32
    zero: np.float32

    @classmethod
    def open(cls, path: Path) -> MaxSimTable:
        """Parse ``model_int8.onnx`` and take the three quantization initializers."""
        try:
            blob = path.read_bytes()
        except OSError as exc:
            raise CommandError(
                f"read potion model {path}: {exc.strerror or exc}",
                hint="stage models/potion/ (model_int8.onnx + tok_onnx.json)",
            ) from exc
        graph = _field_bytes(blob, 7)
        if graph is None:
            raise CommandError(
                f"{path}: no ModelProto.graph — is this an ONNX model?",
                hint="stage the potion dynamic-int8 export, not a checkpoint",
            )
        table: bytes | None = None
        scale: np.float32 | None = None
        zero: int | None = None
        n_init = 0
        for fn, wt, val in _fields(graph):
            # GraphProto.initializer: length-delimited, one TensorProto each.
            if fn != 5 or wt != 2 or not isinstance(val, bytes):
                continue
            n_init += 1
            raw_name = _field_bytes(val, 8)
            if raw_name is None:
                continue
            name = raw_name.decode("utf-8", "replace")
            if name == "embedding_quantized":
                # dims (field 1, repeated varint) must be [63457, 256] and
                # raw_data (field 9) exactly rows*dim bytes; a truncated read
                # would score garbage for the tail rows.
                dims = [v for dfn, dwt, v in _fields(val) if dfn == 1 and dwt == 0]
                if dims != [TABLE_ROWS, TABLE_DIM]:
                    raise CommandError(
                        f"potion table dims {dims} != [{TABLE_ROWS}, {TABLE_DIM}] — the "
                        "artifact is not the one this locator was validated against",
                        hint="re-stage models/potion/ from the pinned SHA256SUMS",
                    )
                raw = _field_bytes(val, 9)
                if raw is None:
                    raise CommandError(
                        "embedding_quantized has no raw_data — external-data exports are "
                        "not supported here",
                        hint="stage the 16 MB self-contained model_int8.onnx",
                    )
                want = TABLE_ROWS * TABLE_DIM
                if len(raw) != want:
                    raise CommandError(
                        f"embedding_quantized raw_data is {len(raw)} bytes, expected {want} "
                        f"({TABLE_ROWS} x {TABLE_DIM} u8)",
                        hint="re-stage models/potion/ from the pinned SHA256SUMS",
                    )
                table = raw
            elif name == "embedding_scale":
                fd = _field_bytes(val, 4)
                if fd is None or len(fd) != 4:
                    raise CommandError(
                        "embedding_scale has no 4-byte float_data",
                        hint="re-stage models/potion/ from the pinned SHA256SUMS",
                    )
                scale = np.frombuffer(fd, dtype="<f4")[0]
            elif name == "embedding_zero_point":
                # Declared data_type 2 (uint8) but stored in int32_data (field 5)
                # as a single byte in this export.
                zd = _field_bytes(val, 5)
                if zd is None or len(zd) != 1:
                    raise CommandError(
                        "embedding_zero_point has no 1-byte int32_data",
                        hint="re-stage models/potion/ from the pinned SHA256SUMS",
                    )
                zero = zd[0]
        if n_init != 3:
            raise CommandError(
                f"potion model has {n_init} initializers, expected the 3-initializer "
                "dynamic-int8 export (embedding_quantized/scale/zero_point)",
                hint="re-stage models/potion/ from the pinned SHA256SUMS",
            )
        if table is None:
            raise CommandError("embedding_quantized missing from the potion graph")
        if scale is None:
            raise CommandError("embedding_scale missing from the potion graph")
        if zero is None:
            raise CommandError("embedding_zero_point missing from the potion graph")
        if abs(float(scale) - float(EXPECTED_SCALE)) > 1e-9 or int(zero) != EXPECTED_ZERO:
            raise CommandError(
                f"potion dequant constants drifted: scale={float(scale)} zero={zero}, "
                f"expected {float(EXPECTED_SCALE)}/{EXPECTED_ZERO} — every MaxSim score "
                "would be wrong, and silently so",
                hint="re-stage models/potion/ from the pinned SHA256SUMS",
            )
        rows = np.frombuffer(table, dtype=np.uint8).reshape(TABLE_ROWS, TABLE_DIM)
        return cls(
            blob=blob,
            raw=rows,
            scale=np.float32(scale),
            zero=np.float32(zero),
        )

    def resident_bytes(self) -> int:
        """Resident bytes: the model file as read (one copy; rows are views)."""
        return len(self.blob)

    def rows(self, ids: Sequence[int]) -> npt.NDArray[np.float32]:
        """Dequantize and L2-normalize token rows into one ``[n, dim]`` f32 block.

        Cast BEFORE subtracting: ``u8 - u8`` underflows below the zero point and
        wraps, which turns every negative weight positive (the oracle's numerics
        gate caught exactly that as max_abs_diff 0.636). An id past the table is
        a zero row, not a read past the buffer.
        """
        idx = np.asarray(ids, dtype=np.int64)
        out = np.zeros((idx.size, TABLE_DIM), dtype=np.float32)
        ok = idx < TABLE_ROWS
        if not ok.all():
            idx = idx[ok]
        if idx.size:
            vals = self.raw[idx].astype(np.float32)
            vals -= self.zero
            vals *= self.scale
            norms = (
                np.sqrt(np.sum(vals * vals, axis=1, keepdims=True, dtype=np.float32))
                + np.float32(1e-32)
            )
            out[ok] = vals / norms
        return out

    def best_window_at(
        self, q_ids: Sequence[int], d_ids: Sequence[int]
    ) -> tuple[float, int]:
        """``(score, window_start_token)`` for one (query, doc) pair.

        A doc shorter than one window is a single window over the whole doc.
        Ties keep the FIRST window (strict ``>``), as the oracle does.
        """
        if not q_ids or not d_ids:
            return 0.0, 0
        q = self.rows(q_ids)
        d = self.rows(d_ids)
        sim = q @ d.T  # [nq, nd], cosine because both sides are row-normalized
        nd = len(d_ids)
        nq = len(q_ids)
        w = min(WINDOW_TOKENS, nd)
        best = _NEG_INF
        best_start = 0
        start = 0
        while True:
            end = min(start + w, nd)
            # Per query token, its best match inside this window; then the mean
            # over query tokens (classic MaxSim restricted to a span).
            maxima = sim[:, start:end].max(axis=1)
            score = float(np.sum(maxima, dtype=np.float32) / np.float32(nq))
            if score > best:
                best = score
                best_start = start
            if end >= nd:
                break
            start += WINDOW_STRIDE
        return best, best_start


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------


def load_tokenizer(path: Path) -> Tokenizer:
    """Load the potion tokenizer with truncation AND padding cleared.

    THE 512 TRAP: ``tok_onnx.json`` ships ``truncation.max_length=512``, and 82%
    of ``quick``'s chunks exceed it. Leaving it on would make every long chunk
    read only its head — the locator would look broken for a reason that is not
    its arithmetic. Asserted rather than trusted: a tokenizer that cannot clear
    it is a hard stop, never a silent cap.
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - system python carries it
        raise CommandError(
            "the `tokenizers` Python package is not importable, and this front end "
            "needs it to read the potion tokenizer",
            hint="install tokenizers (python3-tokenizers); it is needed by --locator "
            "and by `quick --no-daemon`",
        ) from exc
    try:
        tok = Tokenizer.from_file(str(path))
    except Exception as exc:  # tokenizers raises its own Exception family
        raise CommandError(
            f"load locator tokenizer {path}: {exc}",
            hint="re-stage models/potion/ from the pinned SHA256SUMS",
        ) from exc
    tok.no_truncation()
    tok.no_padding()
    if tok.truncation is not None or tok.padding is not None:
        raise CommandError(
            f"potion tokenizer {path} still has truncation/padding set — every long "
            "chunk would be silently capped",
            hint="re-stage models/potion/ or report this tokenizers version",
        )
    return tok


def encode_kept(tok: Tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenise, DROP unknown tokens, keep ids and char offsets aligned.

    Dropping before the matrix build (rather than masking afterwards) is
    model2vec's reference semantics. Python offsets are CHARACTER offsets where
    the oracle's are byte offsets; the window text is sliced from the same body
    the offsets came from, so the two agree by construction.
    """
    enc = tok.encode(text, add_special_tokens=False)
    ids: list[int] = []
    offsets: list[tuple[int, int]] = []
    for i, off in zip(enc.ids, enc.offsets):
        if i != UNK_ID:
            ids.append(i)
            offsets.append((off[0], off[1]))
    return ids, offsets


def _word_start_at_or_before(body: str, pos: int) -> int:
    i = min(pos, len(body))
    while i > 0 and not body[i - 1].isspace():
        i -= 1
    return i


def _word_end_at_or_before(body: str, pos: int) -> int:
    i = min(pos, len(body))
    while i < len(body) and not body[i].isspace():
        i += 1
    return i


def _best_window_text(
    body: str, offsets: Sequence[tuple[int, int]], start: int
) -> str:
    """The text of the best window, aligned to whitespace-word boundaries.

    ``offsets`` is the kept-token char-offset list from [`encode_kept`], one
    entry per token the window grid scored. Aligned to words rather than raw
    character offsets because the judge is a text model and every bench
    measurement sliced on words: half a token's characters scores differently
    from any shipped path.
    """
    if len(offsets) <= WINDOW_TOKENS:
        return body
    lo = _word_start_at_or_before(body, offsets[start][0])
    end_tok = min(start + WINDOW_TOKENS, len(offsets))
    hi = _word_end_at_or_before(body, offsets[end_tok - 1][1])
    return body[lo : max(hi, lo)]


# ---------------------------------------------------------------------------
# The `quick` integration
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LocatorRun:
    """Per-candidate locator output, indexed by SLOT in the rerank order."""

    #: The located window for a windowed candidate, ``None`` for a short one
    #: (whose whole body IS its single window).
    pick_text: list[str | None]
    #: chunk index -> 1-based rank on the static MaxSim leg.
    rank_of: dict[int, int]
    #: Candidates that got a distinct window.
    windowed: int = 0
    #: Wall time for the whole pass (table load + scoring), in ms.
    elapsed_ms: int = 0

    @classmethod
    def empty(cls, n: int) -> LocatorRun:
        return cls(pick_text=[None] * n, rank_of={})


def fuse_judged(order: list[int], window_score: dict[int, float]) -> list[int]:
    """Fuse the judge order with the located-window judge order, RRF(k=60).

    ``order`` arrives sorted by judge score. ``window_score`` is keyed by CHUNK
    ID, not by position: the window texts are produced from the PRE-sort
    candidate order while this function receives the POST-sort (judge) order, so
    a position key would credit a candidate with another candidate's score as
    soon as the judge reorders anything — which is the judge's whole job.

    A candidate with no located window falls to the worst leg rank rather than
    being dropped: a candidate the judge saw must never vanish because a static
    leg missed it.
    """
    if not window_score:
        return list(order)
    judge_rank_of = {chunk_id: rank for rank, chunk_id in enumerate(order)}
    leg = sorted(
        order,
        key=lambda cid: (-window_score.get(cid, _NEG_INF), judge_rank_of[cid]),
    )
    leg_rank = {chunk_id: rank + 1 for rank, chunk_id in enumerate(leg)}
    worst = len(order) + 1
    fused: list[tuple[int, np.float32]] = []
    for judge_rank, chunk_id in enumerate(order):
        jr = np.float32(judge_rank + 1)
        lr = np.float32(leg_rank.get(chunk_id, worst))
        score = np.float32(np.float32(1.0) / (np.float32(60.0) + jr)) + np.float32(
            np.float32(1.0) / (np.float32(60.0) + lr)
        )
        fused.append((chunk_id, score))
    fused.sort(key=lambda pair: (-float(pair[1]), pair[0]))
    return [chunk_id for chunk_id, _score in fused]


def default_potion_dir() -> Path:
    """``EGR_POTION_DIR`` if set, else ``<models root>/potion``.

    The per-model variable predates the shared root and still wins for its own
    artifact; a wheel user who sets only ``EGR_MODELS_DIR`` gets the same place
    an editable install uses.
    """
    import os

    raw = os.environ.get("EGR_POTION_DIR")
    return Path(raw) if raw else models_root() / "potion"


def run(
    query: str,
    chunks: Sequence[QuickChunk],
    order: Sequence[int],
    *,
    mode: str,
    quiet: bool = False,
    err: TextIO,
) -> LocatorRun:
    """Load the table + tokenizer and score every rerank candidate.

    Runs BEFORE the judge: under ``pick`` the located window decides which TEXT
    each windowed candidate is judged on, and under ``maxsim-rrf`` the window
    texts are judged as a second pair set. Nothing here touches the index or
    ``model_id``; it produces one scalar per candidate and, for windowed ones,
    the window text.
    """
    started = time.perf_counter()
    potion_dir = default_potion_dir()
    onnx = potion_dir / "model_int8.onnx"
    tok_path = potion_dir / "tok_onnx.json"
    for f in (onnx, tok_path):
        if not f.is_file():
            raise CommandError(
                f"--locator {mode} needs the potion artifact at {potion_dir} — "
                f"{f} is missing. Run without --locator, or stage models/potion/",
                hint="stage models/potion/, or pass --locator off",
            )
    table = MaxSimTable.open(onnx)
    tok = load_tokenizer(tok_path)

    q_ids, _ = encode_kept(tok, query)
    if not q_ids:
        raise CommandError(
            "the query has no known tokens for the locator's vocabulary — every "
            "window would score 0 and the leg would be noise",
            hint="rephrase the query in English identifiers/words, or pass --locator off",
        )

    out = LocatorRun.empty(len(order))
    scored: list[tuple[int, float]] = []
    for slot, chunk_index in enumerate(order):
        body = chunks[chunk_index].body
        d_ids, offsets = encode_kept(tok, body)
        # A chunk shorter than one window IS one window; that keeps the leg
        # equal-N, one score per candidate however long the chunk.
        if len(d_ids) > WINDOW_TOKENS:
            out.windowed += 1
            score, start = table.best_window_at(q_ids, d_ids)
            out.pick_text[slot] = _best_window_text(body, offsets, start)
        else:
            score, _ = table.best_window_at(q_ids, d_ids)
        scored.append((chunk_index, score))

    # Rank the leg descending; ties break on chunk id so the result does not
    # depend on the incoming order.
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    for rank, (chunk_index, _score) in enumerate(scored):
        out.rank_of[chunk_index] = rank + 1

    out.elapsed_ms = int((time.perf_counter() - started) * 1000)
    if not quiet:
        err.write(
            f"locator: {mode} over {len(order)} candidates ({out.windowed} windowed, "
            f"{len(q_ids)} query tokens, table {table.resident_bytes() / (1024 * 1024):.1f} MB) "
            f"in {out.elapsed_ms} ms\n"
        )
    return out


__all__ = [
    "LocatorRun",
    "MaxSimTable",
    "WINDOW_STRIDE",
    "WINDOW_TOKENS",
    "default_potion_dir",
    "encode_kept",
    "fuse_judged",
    "load_tokenizer",
    "run",
]
