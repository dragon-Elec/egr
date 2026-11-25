"""Python implementation of egr. Rust keeps only the inference daemons.

Layers ported so far: `chunker`, `ceremony`, `store` (SQLite schema, FTS5, the
EGR2 vector file) and `search` (int8 scan, BM25 leg, weighted RRF, per-file cap).
"""

from .search import (
    DEFAULT_K,
    DEFAULT_PER_FILE,
    EmptyQuery,
    IndexEmpty,
    IndexInconsistent,
    NoLegs,
    NotIndexed,
    SearchError,
    SearchHit,
    SearchIndex,
    SearchResult,
    UnsupportedDetail,
    fts_query,
    fts_tokens,
    lexical_hits,
    per_file_cap,
    rrf_weighted,
    to_json,
)
from .store import (
    Fts5Unavailable,
    ModelMismatch,
    ResolvedChunk,
    Store,
    StoreError,
)
from .vectors import VectorFileError, VectorIndex, VectorMeta

__all__ = [
    "DEFAULT_K",
    "DEFAULT_PER_FILE",
    "EmptyQuery",
    "Fts5Unavailable",
    "IndexEmpty",
    "IndexInconsistent",
    "ModelMismatch",
    "NoLegs",
    "NotIndexed",
    "ResolvedChunk",
    "SearchError",
    "SearchHit",
    "SearchIndex",
    "SearchResult",
    "Store",
    "StoreError",
    "UnsupportedDetail",
    "VectorFileError",
    "VectorIndex",
    "VectorMeta",
    "fts_query",
    "fts_tokens",
    "lexical_hits",
    "per_file_cap",
    "rrf_weighted",
    "to_json",
]
