"""Python implementation of egr. Rust keeps only the inference daemons.

Layers ported so far: `chunker`, `ceremony`, `store` (SQLite schema, FTS5, the
EGR2 vector file), `search` (int8 scan, BM25 leg, weighted RRF, per-file cap),
the citation layer: `freshness` (per-hit stale verdicts) and `snippet`
(verbatim `quote` + the `term`/`occurrence`/`preview` locator), and `quick`'s
pure core in `route` (shape predicate, depth/quota plan) and `quick` (union,
strict per-file cap, `slice_words`, `--json` envelope). Those two are imported
by module rather than re-exported: both carry a `to_json`-shaped name that
would collide with `search`'s.
"""

from .freshness import (
    CHANGED,
    DELETED,
    FRESH,
    STALE_STATES,
    UNKNOWN,
    Freshness,
    StatCache,
)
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
from .snippet import (
    QUOTE_MAX,
    SNIPPET_MAX,
    Locator,
    MatchSnippet,
    lexical_snippet,
    occurrence_snippet,
    preview_snippet,
    snippet_for,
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
    "CHANGED",
    "DEFAULT_K",
    "DEFAULT_PER_FILE",
    "DELETED",
    "EmptyQuery",
    "FRESH",
    "Freshness",
    "Fts5Unavailable",
    "IndexEmpty",
    "IndexInconsistent",
    "Locator",
    "MatchSnippet",
    "ModelMismatch",
    "NoLegs",
    "NotIndexed",
    "QUOTE_MAX",
    "ResolvedChunk",
    "SNIPPET_MAX",
    "STALE_STATES",
    "SearchError",
    "SearchHit",
    "SearchIndex",
    "SearchResult",
    "StatCache",
    "Store",
    "StoreError",
    "UNKNOWN",
    "UnsupportedDetail",
    "VectorFileError",
    "VectorIndex",
    "VectorMeta",
    "fts_query",
    "fts_tokens",
    "lexical_hits",
    "lexical_snippet",
    "occurrence_snippet",
    "per_file_cap",
    "preview_snippet",
    "rrf_weighted",
    "snippet_for",
    "to_json",
]
