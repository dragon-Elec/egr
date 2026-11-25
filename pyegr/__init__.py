"""Python implementation of egr. Rust keeps only the inference daemons.

Layers ported so far: `chunker`, `ceremony`, and `search` (the EGR2 reader plus
vector scan, FTS5 BM25 leg, weighted RRF and the per-file cap).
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
from .vectors import VectorFileError, VectorIndex, VectorMeta

__all__ = [
    "DEFAULT_K",
    "DEFAULT_PER_FILE",
    "EmptyQuery",
    "IndexEmpty",
    "IndexInconsistent",
    "NoLegs",
    "NotIndexed",
    "SearchError",
    "SearchHit",
    "SearchIndex",
    "SearchResult",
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
