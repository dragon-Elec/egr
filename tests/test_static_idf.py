"""`EGR_STATIC_IDF`: weighting, the off-identity, and the knob.

The table is synthetic (8 rows, the shipped 256 width) so the suite needs no
16 MB artifact; the arithmetic under test is the weighting, not the export.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from pyegr import locator
from pyegr.errors import CommandError
from pyegr.potion import LocalStaticEmbedder
from pyegr.static_idf import SIF_A, StaticIdfEmbedder, static_idf_mode

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tokenizers import Tokenizer

ROWS = 8


class _Enc:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids
        self.offsets: list[tuple[int, int]] = []


class _Tok:
    """Word-splitting stand-in for the potion tokenizer: one id per word."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> _Enc:
        return _Enc([self.vocab[word] for word in text.split()])


VOCAB = {"common": 0, "rare": 1, "a": 2, "b": 3, "unseen": 4}
DOCS = ["common a a", "common b", "common rare"]


def _table() -> locator.MaxSimTable:
    raw = (np.arange(ROWS * locator.TABLE_DIM, dtype=np.uint32) % 251).astype(
        np.uint8
    ).reshape(ROWS, locator.TABLE_DIM)
    return locator.MaxSimTable(
        blob=b"",
        raw=raw,
        scale=np.float32(locator.EXPECTED_SCALE),
        zero=np.float32(locator.EXPECTED_ZERO),
    )


def _embedder(mode: str) -> StaticIdfEmbedder:
    return StaticIdfEmbedder(_table(), cast("Tokenizer", _Tok(VOCAB)), DOCS, mode)


def test_off_is_the_exact_local_static_vector() -> None:
    plain = LocalStaticEmbedder(_table(), cast("Tokenizer", _Tok(VOCAB)))
    weighted = _embedder("off")
    for text in ("common a", "common rare", "common a a b"):
        assert weighted._vector(text) == plain._vector(text), text


def test_idf_weights_are_smooth_and_document_frequency_based() -> None:
    emb = _embedder("idf")
    # df(common)=3 of 3 docs, df(rare)=1, unseen=0.
    assert emb._weight(0) == pytest.approx(1.0)  # log(4/4) + 1
    assert emb._weight(1) == pytest.approx(math.log(4 / 2) + 1.0)
    assert emb._weight(4) == pytest.approx(math.log(4 / 1) + 1.0)
    assert emb._weight(1) > emb._weight(0)


def test_sif_weights_are_the_published_constant_over_probability() -> None:
    emb = _embedder("sif")
    # 7 tokens: common 3, a 2, b 1, rare 1.
    total = 7
    assert emb._weight(0) == pytest.approx(SIF_A / (SIF_A + 3 / total))
    assert emb._weight(1) == pytest.approx(SIF_A / (SIF_A + 1 / total))
    assert emb._weight(1) > emb._weight(0)  # rare outweighs common


def test_idf_moves_the_vector_toward_the_rare_token() -> None:
    plain = LocalStaticEmbedder(_table(), cast("Tokenizer", _Tok(VOCAB)))
    idf = _embedder("idf")

    def cos(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return float(np.dot(np.asarray(a), np.asarray(b)))

    docs = plain._vector("common rare")
    docs_idf = idf._vector("common rare")
    assert docs != docs_idf
    rare = plain._vector("rare")
    assert cos(docs_idf, rare) > cos(docs, rare)


@pytest.mark.parametrize("mode", ["off", "idf", "sif"])
def test_pooled_vectors_stay_unit_length(mode: str) -> None:
    vec = _embedder(mode)._vector("common a rare")
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)


def test_an_empty_text_is_the_zero_vector() -> None:
    assert _embedder("idf")._vector("") == (0.0,) * locator.TABLE_DIM


def test_unknown_token_past_the_table_is_refused() -> None:
    class PastTable(_Tok):
        def encode(self, text: str, add_special_tokens: bool = False) -> _Enc:
            return _Enc([ROWS])

    with pytest.raises(CommandError):
        emb = StaticIdfEmbedder(
            _table(), cast("Tokenizer", PastTable(VOCAB)), DOCS, "off"
        )
        emb._vector("x")


def test_the_knob_defaults_to_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGR_STATIC_IDF", raising=False)
    assert static_idf_mode() == "off"


@pytest.mark.parametrize("mode", ["idf", "sif"])
def test_the_knob_accepts_its_modes(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EGR_STATIC_IDF", mode)
    assert static_idf_mode() == mode


def test_a_typo_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_STATIC_IDF", "idff")
    with pytest.raises(CommandError):
        static_idf_mode()
