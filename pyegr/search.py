"""`egr search`: vector scan + BM25 leg + weighted RRF + per-file cap.

Ported from `src/search.rs` and `src/commands/search.rs` (the `search`
behaviour, not `quick`'s drop-instead-of-backfill variant).

Scope of this port:
  * EGR2 scan (`pyegr.vectors`), exact brute force, scoped or not;
  * the FTS5 lexical leg, query construction included (`fts_query`);
  * weighted RRF (K=60, leg weights 0..=4) and the per-file cap with backfill;
  * the `--detail` ladder: `paths`, `snippet` (`pyegr.snippet`) and `full`;
  * `--path` scoping, applied to BOTH legs before fusion, like `cmd_search`;
  * result shape: `legs`, `cosine`, `bm25`, `line`/`line_end`, `rrf`, `match`,
    `body`, and the `timings_ms` stage split.

Not ported, deliberately: freshness (`stale`/`indexed_mtime`, added by the CLI
layer), the daemon client's socket-cost counters, and the CLI envelope. A
caller that needs a query vector supplies one; `pyegr.stub_embedder` reproduces
the oracle's stub backend so parity is checkable without a model.

`cosine_source` belongs to the `quick` JSON, not `search`'s: `search` emits
`cosine` as the vector leg's score and no provenance key. The field here names
the leg anyway, because a reader of the dataclass needs it.
"""

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Self, Sequence

import numpy as np
import numpy.typing as npt

from .snippet import MatchSnippet, snippet_for
from .vectors import VectorIndex, VectorMeta, read_meta

RRF_K = 60.0
DEFAULT_K = 10
DEFAULT_PER_FILE = 3
MAX_K = 100
OVERFETCH = 4  # both legs fetch k*4 candidates, as cmd_search does


class SearchError(Exception):
    """Base for every failure this module reports."""


class NotIndexed(SearchError):
    """`<root>/egr/index.db` does not exist — a read must not create it."""


class EmptyQuery(SearchError):
    """Whitespace-only query: the worst failure shape is a confident answer."""


class NoLegs(SearchError):
    """Both leg weights are 0, so no combination of the index can answer."""


class IndexEmpty(SearchError):
    """The index exists but holds no chunks."""


class IndexInconsistent(SearchError):
    """DB and vector file disagree, or a fused id vanished from the DB."""


class UnsupportedDetail(SearchError):
    """`--detail` outside `paths`/`snippet`/`full` (usage class in the CLI)."""


# ---------------------------------------------------------------------------
# FTS5 query sanitizing (§9.7 in the Rust tree)
# ---------------------------------------------------------------------------


def fts_tokens(raw: str) -> list[str]:
    """Split a query into word tokens (alphanumeric + `_`), case preserved."""
    out: list[str] = []
    cur: list[str] = []
    for ch in raw:
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def fts_query(raw: str) -> str:
    """A well-formed FTS5 MATCH expression: every token quoted, prefixed, ANDed.

    `"token"*` — the star sits OUTSIDE the closing quote; inside the quotes a
    `*` is literal and matches nothing. Quoting is the injection defence, the
    star is what makes `"getuser"*` find `getUserById`. Empty when the query
    has no word characters (the caller skips the lexical leg).
    """
    return " ".join(f'"{t}"*' for t in fts_tokens(raw))


def escape_like(s: str) -> str:
    """Escape LIKE wildcards for `ESCAPE '~'` (kept for parity/helpers)."""
    return s.replace("~", "~~").replace("%", "~%").replace("_", "~_")


# ---------------------------------------------------------------------------
# Lexical leg
# ---------------------------------------------------------------------------

_LEXICAL_SQL = (
    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts "
    "JOIN chunks c ON c.id = chunks_fts.rowid "
    "WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?"
)

# Same statement with the scope predicate in the WHERE clause, not as a
# post-filter: `LIMIT` must still yield `limit` IN-SCOPE rows (S2+S3+R4).
_LEXICAL_SQL_SCOPED = (
    "SELECT c.id, -bm25(chunks_fts) FROM chunks_fts "
    "JOIN chunks c ON c.id = chunks_fts.rowid "
    "WHERE chunks_fts MATCH ? "
    "AND (c.path = ? OR c.path LIKE ? ESCAPE '~') "
    "ORDER BY rank LIMIT ?"
)


def lexical_hits(
    conn: sqlite3.Connection,
    fts_match: str,
    limit: int,
    *,
    scope: str | None = None,
) -> list[tuple[int, float]]:
    """Run the sanitized MATCH and return `(chunk_id, bm25)` best-first.

    `ORDER BY rank` is FTS5's ascending bm25 (more negative = better), so
    negating it yields a positive score in descending relevance order.
    `scope` is a canonical absolute path: an exact file match or a
    separator-aware directory prefix, escaped so `x%` cannot match `xyz/`.
    """
    if not fts_match:
        return []
    if scope is None:
        rows = conn.execute(_LEXICAL_SQL, (fts_match, limit)).fetchall()
    else:
        rows = conn.execute(
            _LEXICAL_SQL_SCOPED,
            (fts_match, scope, f"{escape_like(scope)}/%", limit),
        ).fetchall()
    # Rust reads this column as f32 (`get::<_, f32>`), so cast: the wire's 4
    # decimals otherwise disagree at a rounding boundary (measured: a bm25 of
    # 8.69135006 prints 8.6913 from f32 and 8.6914 from f64).
    return [(int(cid), float(np.float32(score))) for cid, score in rows]


def ids_under_scope(conn: sqlite3.Connection, scope: str) -> set[int]:
    """Chunk ids whose path IS `scope` (a file) or sits under `scope/` (a dir).

    The vector leg has no WHERE clause, so it needs the id set; the lexical leg
    filters in SQL. One definition of the scope predicate, mirroring
    `Store::ids_under_scope` (`src/store/chunks.rs:276`).
    """
    rows = conn.execute(
        "SELECT id FROM chunks WHERE path = ? OR path LIKE ? ESCAPE '~'",
        (scope, f"{escape_like(scope)}/%"),
    ).fetchall()
    return {int(r[0]) for r in rows}


def normalize_query(q: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Unit-normalize with SEQUENTIAL f32 accumulation, as `cmd_search` does.

    `np.sum` uses pairwise summation, which is more accurate than the Rust
    `iter().sum::<f32>()` and therefore lands on the other side of a rounding
    boundary often enough to matter: measured, a true cosine of 0.1381500214
    moved 3e-8 under pairwise and printed 0.1381 instead of the oracle's
    0.1382. Same order of additions = same f32 query = same printed number.
    """
    acc = np.float32(0.0)
    for x in q:
        acc = np.float32(acc + np.float32(x * x))
    norm = np.float32(np.sqrt(acc))
    if norm > 0.0:
        return (q / norm).astype(np.float32, copy=False)
    return q


def _elapsed_ms(start: float) -> int:
    """Truncating milliseconds, as `Instant::elapsed().as_millis()`."""
    return int((time.perf_counter() - start) * 1000)


def _scan_scoped(
    vi: VectorIndex, q: npt.NDArray[np.float32], fetch: int, allowed: set[int]
) -> list[tuple[int, float]]:
    """Rank only in-scope rows, keeping `scan`'s exact order and scores.

    `scan_scoped` in Rust skips the dot product for out-of-scope rows; the
    RESULT is the same ranking either way, because a score does not depend on
    which other rows exist. Scoring every row and filtering afterwards trades
    a wasted dot product per out-of-scope row for not reaching into
    `pyegr.vectors`' private buffers — the same trade `search.scan` already
    makes (`scan` dequantizes in blocks). Full-ranking-then-truncate also
    keeps the `(score desc, row asc)` tie-break identical to the oracle's.
    """
    if not allowed:
        return []
    ranked = vi.scan(q, vi.count)
    return [(cid, score) for cid, score in ranked if cid in allowed][:fetch]


# ---------------------------------------------------------------------------
# Fusion and diversity
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FusedHit:
    id: int
    rrf: float
    leg_vec: int | None
    leg_lex: int | None


def rrf_weighted(
    vec_hits: Sequence[tuple[int, float]],
    lex_hits: Sequence[tuple[int, float]],
    top_k: int,
    vec_weight: float = 1.0,
    lex_weight: float = 1.0,
) -> list[FusedHit]:
    """Weighted reciprocal-rank fusion, K=60.

    RRF is fusion BOOKKEEPING, not relevance: a rank-1 single-leg hit
    (1/61 = 0.0164) scores below a rank-8 both-legs hit (2/68 = 0.0294).
    Callers must judge on `leg_vec`/`leg_lex` and the raw leg scores, never on
    `rrf`. A leg with weight 0 contributes no score and claims no rank.
    """
    score: dict[int, float] = {}
    leg_vec: dict[int, int] = {}
    leg_lex: dict[int, int] = {}
    for rank, (cid, _) in enumerate(vec_hits):
        if vec_weight > 0.0:
            score[cid] = score.get(cid, 0.0) + vec_weight / (RRF_K + rank + 1.0)
            leg_vec.setdefault(cid, rank + 1)
    for rank, (cid, _) in enumerate(lex_hits):
        if lex_weight > 0.0:
            score[cid] = score.get(cid, 0.0) + lex_weight / (RRF_K + rank + 1.0)
            leg_lex.setdefault(cid, rank + 1)
    ordered = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    return [
        FusedHit(
            id=cid,
            rrf=rrf,
            leg_vec=leg_vec.get(cid),
            leg_lex=leg_lex.get(cid),
        )
        for cid, rrf in ordered[:top_k]
    ]


def per_file_cap(
    fused: Sequence[FusedHit],
    path_of: Callable[[int], str | None],
    cap: int,
) -> tuple[list[FusedHit], int]:
    """Keep at most `cap` rows per path, backfilling the overflow in order.

    `cap == 0` is the identity. Returns `(selected, suppressed)` where
    `suppressed` counts rows the cap moved down BEFORE backfill restored them.
    An unmappable id is kept (the caller surfaces it) and never consumes a
    file's budget.
    """
    if cap == 0:
        return list(fused), 0
    per_path: dict[str, int] = {}
    kept: list[FusedHit] = []
    overflow: list[FusedHit] = []
    suppressed = 0
    for hit in fused:
        p = path_of(hit.id)
        if p is None:
            kept.append(hit)
            continue
        seen = per_path.get(p, 0)
        if seen < cap:
            per_path[p] = seen + 1
            kept.append(hit)
        else:
            suppressed += 1
            overflow.append(hit)
    kept.extend(overflow)
    return kept, suppressed


# ---------------------------------------------------------------------------
# Result shape
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchTimings:
    """The oracle's `timings_ms` split, key for key (SPEC §2.5).

    Zeros are a CLAIM, not a gap: a stage reports 0 when it did not run, so
    "the model did not load" and "FTS did not run" are facts on the wire. The
    vector/lexical/resolve stages are measured here; the CLI layer fills in
    what only it can see (`store_open`, `query_embed`, `total`) with
    :func:`dataclasses.replace`.

    `via_daemon` is a bool and `fallback_pages` a count — the oracle emits
    them in the same object under the same names.
    """

    embedder_load: int = 0
    session_load: int = 0
    tokenizer_load: int = 0
    store_open: int = 0
    query_embed: int = 0
    vector_scan: int = 0
    lexical: int = 0
    resolve: int = 0
    daemon: int = 0
    fallback_pages: int = 0
    via_daemon: bool = False
    total: int = 0

    def as_json(self) -> dict[str, int | bool]:
        """Wire object in the ORACLE's key order (byte parity, not just keys)."""
        return {
            "embedder_load": self.embedder_load,
            "session_load": self.session_load,
            "tokenizer_load": self.tokenizer_load,
            "store_open": self.store_open,
            "query_embed": self.query_embed,
            "vector_scan": self.vector_scan,
            "lexical": self.lexical,
            "resolve": self.resolve,
            "daemon": self.daemon,
            "fallback_pages": self.fallback_pages,
            "via_daemon": self.via_daemon,
            "total": self.total,
        }


@dataclass(frozen=True, slots=True)
class SearchHit:
    rank: int
    chunk_id: int
    path: str
    line: int
    line_end: int
    leg_vector: int | None
    leg_lexical: int | None
    cosine: float | None
    bm25: float | None
    rrf: float
    cosine_source: str | None
    body: str | None = None
    match: MatchSnippet | None = None

    @property
    def legs(self) -> dict[str, int | None]:
        return {"vector": self.leg_vector, "lexical": self.leg_lexical}


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    k: int
    files: int
    suppressed_same_file: int
    results: list[SearchHit] = field(default_factory=list)
    timings: SearchTimings = field(default_factory=SearchTimings)


def _wire(value: float | None, places: int) -> object:
    """Render a float at the wire's precision (`{:.4}` / `{:.6}`)."""
    if value is None:
        return None
    # Fixed, not float: the value is right either way, but the TEXT has to carry
    # the oracle's decimal places or a byte diff reads as a ranking change.
    from .jsonout import Fixed

    return Fixed(value, places)


def to_json(result: SearchResult) -> dict[str, object]:
    """The `search --json` shape, minus freshness (the CLI layer adds it).

    `match` appears only at `--detail snippet`, `body` only at `full`, and in
    that order after `rrf` — the oracle's key order is the contract, so a
    caller diffing bytes sees none. `timings_ms` is always present with all 12
    keys; a stage that did not run reports 0 rather than vanishing.
    """
    hits: list[dict[str, object]] = []
    for h in result.results:
        entry: dict[str, object] = {
            "rank": h.rank,
            "path": h.path,
            "line": h.line,
            "line_end": h.line_end,
            "legs": h.legs,
            "cosine": _wire(h.cosine, 4),
            "bm25": _wire(h.bm25, 4),
            "rrf": _wire(h.rrf, 6),
        }
        if h.match is not None:
            entry["match"] = {
                "line": h.match.line,
                "text": h.match.text,
                "synthetic": h.match.synthetic,
                "locator": str(h.match.locator),
                "quote": h.match.quote,
                "quote_truncated": h.match.quote_truncated,
            }
        if h.body is not None:
            entry["body"] = h.body
        hits.append(entry)
    return {
        "query": result.query,
        "k": result.k,
        "files": result.files,
        "suppressed_same_file": result.suppressed_same_file,
        "results": hits,
        "timings_ms": result.timings.as_json(),
    }


# ---------------------------------------------------------------------------
# The search itself
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Chunk:
    id: int
    path: str
    start_line: int
    end_line: int
    mtime: int
    size: int


class SearchIndex:
    """An existing `<root>/egr/index.db` + `vectors.bin`, opened read-only."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        db_path = index_dir / "index.db"
        if not db_path.is_file():
            raise NotIndexed(
                f"not indexed: {index_dir.parent} — run `egr index <path>` first"
            )
        try:
            self.conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
            self.conn.execute("PRAGMA query_only=ON")
            self.vectors = VectorIndex(index_dir / "vectors.bin")
        except BaseException:
            self.conn.close()
            raise

    @classmethod
    def open_root(cls, root: Path) -> Self:
        """Open the index rooted at `root` (chunks live in `root/egr/`)."""
        return cls(root / "egr")

    def count(self) -> int:
        row = self.conn.execute("SELECT count(*) FROM chunks").fetchone()
        return int(row[0]) if row else 0

    def vector_meta(self) -> VectorMeta:
        return read_meta(self.index_dir / "vectors.bin")

    def _resolve(self, ids: Iterable[int]) -> list[_Chunk]:
        out: list[_Chunk] = []
        for cid in ids:
            row = self.conn.execute(
                "SELECT id, path, start_line, end_line, mtime, size "
                "FROM chunks WHERE id=?",
                (cid,),
            ).fetchone()
            if row is None:
                raise IndexInconsistent(
                    f"chunk {cid} vanished from DB — index inconsistent; "
                    "rerun `egr index`"
                )
            out.append(
                _Chunk(
                    id=int(row[0]),
                    path=str(row[1]),
                    start_line=int(row[2]),
                    end_line=int(row[3]),
                    mtime=int(row[4]),
                    size=int(row[5]),
                )
            )
        return out

    def _body(self, cid: int) -> str:
        row = self.conn.execute(
            "SELECT body FROM chunks_fts WHERE rowid=?", (cid,)
        ).fetchone()
        if row is None:
            raise IndexInconsistent(
                f"chunk {cid} body missing — index inconsistent; rerun `egr index`"
            )
        return str(row[0])

    def search(
        self,
        query: str,
        query_vector: npt.ArrayLike | None,
        *,
        k: int = DEFAULT_K,
        per_file: int = DEFAULT_PER_FILE,
        vec_weight: float = 1.0,
        lex_weight: float = 1.0,
        detail: str = "paths",
        scope: str | None = None,
    ) -> SearchResult:
        """Fuse the two legs and emit up to `k` hits.

        `scope` is a CANONICAL absolute path (the CLI resolves and
        canonicalizes it; a vanished scope is that layer's early return, S8).
        It restricts BOTH legs before fusion — a post-fusion filter would be a
        different ranking, not a narrower one.
        """
        if not query.strip():
            raise EmptyQuery("empty query — provide search terms")
        k = min(max(k, 1), MAX_K)
        if vec_weight <= 0.0 and lex_weight <= 0.0:
            raise NoLegs(
                "vector and lexical weights are both 0 — nothing can match"
            )
        if detail not in ("paths", "snippet", "full"):
            raise UnsupportedDetail(
                f"detail {detail!r} is not one of paths/snippet/full"
            )
        db_count = self.count()
        if db_count == 0:
            raise IndexEmpty("index empty — run `egr index <path>` first")
        meta = self.vector_meta()
        if meta.count != db_count:
            raise IndexInconsistent(
                f"index inconsistent: DB has {db_count} chunks, vector file "
                f"has {meta.count} — rerun `egr index`"
            )
        allowed = ids_under_scope(self.conn, scope) if scope is not None else None

        vec_hits: list[tuple[int, float]] = []
        vector_scan_ms = 0
        if vec_weight > 0.0:
            if query_vector is None:
                raise SearchError(
                    "a vector leg is weighted in but no query vector was supplied"
                )
            q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            if q.size != self.vectors.dim:
                raise SearchError(
                    f"query vector dim {q.size} != index dim {self.vectors.dim}"
                )
            q = normalize_query(q)
            fetch = max(1, min(k * OVERFETCH, db_count))
            t_scan = time.perf_counter()
            vec_hits = (
                self.vectors.scan(q, fetch)
                if allowed is None
                else _scan_scoped(self.vectors, q, fetch, allowed)
            )
            vector_scan_ms = _elapsed_ms(t_scan)

        lex_hits: list[tuple[int, float]] = []
        lexical_ms = 0
        if lex_weight > 0.0:
            t_lex = time.perf_counter()
            lex_hits = lexical_hits(
                self.conn, fts_query(query), k * OVERFETCH, scope=scope
            )
            lexical_ms = _elapsed_ms(t_lex)

        fused = rrf_weighted(vec_hits, lex_hits, k, vec_weight, lex_weight)
        if not fused:
            # No hits, but the stages that DID run keep their numbers: the
            # zeros contract is a proof, not decoration (§2.5).
            return SearchResult(
                query=query,
                k=k,
                files=0,
                suppressed_same_file=0,
                results=[],
                timings=SearchTimings(
                    vector_scan=vector_scan_ms, lexical=lexical_ms
                ),
            )

        # `resolve` covers id→row, the per-file cap's lookups and the body
        # reads, exactly as `cmd_search`'s `t_resolve` does: the stage is "turn
        # chunk ids into printable rows".
        t_resolve = time.perf_counter()
        all_ids = [h.id for h in fused]
        resolved_all = self._resolve(all_ids)
        path_of = {c.id: c.path for c in resolved_all}
        kept, suppressed = per_file_cap(
            fused, lambda cid: path_of.get(cid), per_file
        )
        resolved = self._resolve([h.id for h in kept])

        vec_score = dict(vec_hits)
        lex_score = dict(lex_hits)
        bodies: dict[int, str] = {}
        if detail != "paths":
            bodies = {c.id: self._body(c.id) for c in resolved}
        resolve_ms = _elapsed_ms(t_resolve)

        # Query tokens for snippet centring: the FTS leg's own tokenization, so
        # the locator claims exactly the terms the lexical leg matched.
        tokens = fts_tokens(query)

        hits: list[SearchHit] = []
        for rank, (chunk, fh) in enumerate(zip(resolved, kept), start=1):
            cosine = (
                float(vec_score[chunk.id])
                if fh.leg_vec is not None and chunk.id in vec_score
                else None
            )
            bm25 = (
                float(lex_score[chunk.id])
                if fh.leg_lex is not None and chunk.id in lex_score
                else None
            )
            match = None
            if detail == "snippet":
                match = snippet_for(
                    bodies[chunk.id],
                    chunk.start_line,
                    tokens,
                    leg_lexical=fh.leg_lex is not None,
                )
            hits.append(
                SearchHit(
                    rank=rank,
                    chunk_id=chunk.id,
                    path=chunk.path,
                    line=chunk.start_line,
                    line_end=chunk.end_line,
                    leg_vector=fh.leg_vec,
                    leg_lexical=fh.leg_lex,
                    cosine=cosine,
                    bm25=bm25,
                    rrf=fh.rrf,
                    cosine_source="vector" if cosine is not None else None,
                    # Bodies ARE read at snippet detail (the locator needs the
                    # text) but only `full` emits them: `body` is a wire field
                    # with its own size budget, not a by-product of the read.
                    body=bodies.get(chunk.id) if detail == "full" else None,
                    match=match,
                )
            )
        return SearchResult(
            query=query,
            k=k,
            files=len({c.path for c in resolved}),
            suppressed_same_file=suppressed,
            results=hits,
            timings=SearchTimings(
                vector_scan=vector_scan_ms,
                lexical=lexical_ms,
                resolve=resolve_ms,
            ),
        )

    def close(self) -> None:
        self.conn.close()
        self.vectors.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
