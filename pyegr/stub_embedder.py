"""The deterministic stub backend, ported from `src/embedder.rs`.

`StubEmbedder` turns `blake3(text || round_le_u32)` bytes into a unit vector:
one hash round per 32 components, value `(byte - 127.5) / 127.5`, then
normalize. It is NOT semantic — its only job is to exercise the pipeline and
make scan/score/merge correctness testable without a model. `search` parity
uses it because it is deterministic: the probes' vector-leg numbers are
meaningless as quality, and perfect as a fixture.

Ported here because `search` needs the query-side half of the same function
the indexer used; the real backends need ort/burn and are out of this lane.
"""

import numpy as np
import numpy.typing as npt
from blake3 import blake3

STUB_DIM = 256
_SCALE = np.float32(127.5)


def embed_text(text: str, dim: int = STUB_DIM) -> npt.NDArray[np.float32]:
    """One text -> one unit vector, byte-identical to the Rust stub."""
    v = np.empty(dim, dtype=np.float32)
    raw = text.encode()
    off = 0
    round_no = 0
    while off < dim:
        digest = blake3(raw + round_no.to_bytes(4, "little")).digest()
        for byte in digest:
            if off >= dim:
                break
            v[off] = (np.float32(byte) - _SCALE) / _SCALE
            off += 1
        round_no += 1
    # Sequential f32 accumulation, matching `v.iter().map(|x| x * x).sum::<f32>()`.
    acc = np.float32(0.0)
    for x in v:
        acc = np.float32(acc + np.float32(x * x))
    norm = np.float32(np.sqrt(acc))
    if norm > 0.0:
        v /= norm
    return v


def query_vector(query: str, dim: int = STUB_DIM) -> npt.NDArray[np.float32]:
    """Query-side embedding: the stub applies no ceremony, so raw text."""
    return embed_text(query, dim)
