"""`quick`'s decision-and-assembly layer, ported from `src/quick/`.

This module is the part of `quick` that needs no model: the union of the two
candidate legs, the strict per-file cap, the rerank slice unit, the run's
verdict shapes and the `--json` envelope. The model-dependent halves (walk,
chunk, potion scores, the judge call) live in later lanes and feed this module
already-scored legs; that seam is what makes the ordering and the envelope
testable against the oracle without loading a weight.

Ported order of operations, because the order is the behaviour:

1. the union takes static hits first, uncapped, then BM25 hits while the union
   is short, then truncates to `union_cap` (see `assemble`);
2. RRF is computed over both legs for PARITY only -- it never orders output;
3. the judge's order replaces the union order when it is non-empty;
4. the strict per-file cap runs on that final order, with no backfill;
5. `k` is taken last, and `files` counts the distinct paths that survived.

`rrf` is emitted and never thresholded: a rank-1 single-leg hit (1/61) scores
below a rank-8 both-legs hit (2/68). `quick`'s order is the deciding leg's
score (judge logit/cosine, or the static cosine under `--fast`).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .budget import projected_seconds
from .errors import CommandError
from .render import parse_detail
from .route import LEXICAL_STATES, Plan, lexical_state, words_of
from .search import FusedHit, fts_tokens, rrf_weighted
from .snippet import snippet_for

#: Rerank slice length in words (~110 words ~ 150 tokens) -- the DEFAULT; the
#: live value comes from `--rerank-slice-words`.
#:
#: Measured against whole-chunk rerank on the same query set: sliced 8/12
#: rank-1 at 2.59 s vs whole 3/12 at 4.62 s -- slicing is both faster (f2llm
#: truncates at 2048 tokens) and better (whole chunks are ~700 tokens of
#: padding around the signal). Slices are cut from the chunk head. `0` means
#: "use the whole chunk".
SLICE_WORDS = 110

#: `--per-file` default for `quick`: 1, not `search`'s 3. At most one chunk per
#: distinct path, because a second chunk of a file already in the list is a
#: duplicate answer, not extra recall. `0` disables the cap.
DEFAULT_PER_FILE = 1

#: `"static+rerank"` (the judge ran) | `"static-only"` (`--fast`, or no
#: semantic judge exists -- reranking with stub hash noise can only hurt).
MODE_RERANK = "static+rerank"
MODE_STATIC_ONLY = "static-only"
MODES: tuple[str, ...] = (MODE_RERANK, MODE_STATIC_ONLY)


def slice_words(body: str, words: int) -> str:
    """The rerank unit: the first `words` whitespace-separated words, joined by
    a single space. `words == 0` returns the whole chunk unchanged.

    This string REACHES THE JUDGE (slices are embedded/scored), so
    `--rerank-slice-words` is an input-shape knob in the same class as
    `--chunk-max-chars`. It is deliberately NOT in the ceremony digest because
    `quick` is a no-index, read-only path: the slice feeds a transient in-memory
    call and is never persisted, so there is no cache key for a change to miss.

    The join is on ' ', so the result NEVER contains a newline -- which is why
    a token scan over a slice can only ever report the chunk's first line. That
    is the bug `render.snippet_for` fixed by scanning the BODY instead; this
    function is the reason citations are previews, and its newline-freedom is
    pinned by a test.
    """
    if words == 0:
        return body
    return " ".join(words_of(body)[:words])


@dataclass(frozen=True, slots=True)
class QuickChunk:
    """One chunk of one file, with REAL source line numbers from the chunker --
    never chunk ordinals (`line` is what the result `match` anchors on).

    `index` is the 0-based position in the run's chunk list; the legs address
    chunks by 1-based id (`index + 1`), matching the oracle's rowid convention.
    The Rust side stores `(offset, len)` into one arena `String`; Python slices
    copy, so the arena has no analogue here and the chunker lane owns retention.
    """

    path: str
    line: int
    line_end: int
    body: str


@dataclass(frozen=True, slots=True)
class Skips:
    """The `skipped` object: every category counted, by the pass that read the
    bodies. One counter per file, never seeded from the census (which
    double-counts: a single NUL file once reported `binary: 2`)."""

    binary: int = 0
    too_big: int = 0
    non_utf8: int = 0
    failed: int = 0

    def as_json(self) -> dict[str, int]:
        return {
            "binary": self.binary,
            "too_big": self.too_big,
            "non_utf8": self.non_utf8,
            "failed": self.failed,
        }


@dataclass(frozen=True, slots=True)
class Rerank:
    """What the judge stage produced, or the default when it did not run.

    `order` is chunk INDEXES (0-based) in judge order; `scores` maps the same
    indexes to the deciding score. `mode` is the run's mode, because only the
    judge stage knows whether it actually ran: a stub backend skips the rerank
    with a note and leaves `mode` at static-only, and `est_seconds` must
    describe the work that ran, not the plan.
    """

    order: tuple[int, ...] = ()
    scores: Mapping[int, float] = field(default_factory=dict)
    mode: str = MODE_STATIC_ONLY
    #: The judge that decided the order, by artifact identity. `None` when no
    #: rerank ran. `mode` says a rerank ran; this says WHAT ran it.
    judge: str | None = None
    #: Names the model behind `cosine` when the judge produced it:
    #: `"rerank"` (hs1 logit) | `"rerank_cosine"` (embedder cosine). Falls back
    #: to `"rerank"` when unset.
    judge_source: str | None = None
    #: Judge pairs actually paid -- machine-checkable, because `maxsim-rrf`
    #: pays a second draw on every windowed candidate and a report claiming
    #: otherwise is why this number exists.
    pairs: int = 0


@dataclass(frozen=True, slots=True)
class QuickTimings:
    """The oracle's `timings_ms` split, key for key (SPEC §2.5).

    Integers in milliseconds; `0` means the stage did NOT run, so `--fast`
    reporting `rerank=0 judge_load=0 embedder_load=0` makes "the judge was not
    loaded" machine-checkable.

    `judge_load` is the JUDGE's own load cost and `embedder_load` is kept at the
    same value for parser compatibility -- for `quick` it has always meant the
    rerank backend's load, never the index embedder's. Keeping one number for
    both would make "which model did this run pay for?" unanswerable.
    """

    walk: int = 0
    static: int = 0
    fts: int = 0
    rerank: int = 0
    judge_load: int = 0
    embedder_load: int = 0
    session_load: int = 0
    tokenizer_load: int = 0
    daemon: int = 0
    judge: int = 0
    via_daemon: bool = False
    locator: int = 0
    judge_pairs: int = 0
    total: int = 0

    def as_json(self) -> dict[str, int | bool]:
        """Wire object in the ORACLE's key order (byte parity, not just keys)."""
        return {
            "walk": self.walk,
            "static": self.static,
            "fts": self.fts,
            "rerank": self.rerank,
            "judge_load": self.judge_load,
            "embedder_load": self.embedder_load,
            "session_load": self.session_load,
            "tokenizer_load": self.tokenizer_load,
            "daemon": self.daemon,
            "judge": self.judge,
            "via_daemon": self.via_daemon,
            "locator": self.locator,
            "judge_pairs": self.judge_pairs,
            "total": self.total,
        }


@dataclass(frozen=True, slots=True)
class QuickHit:
    """One result row, before rendering."""

    path: str
    line: int
    line_end: int
    #: 1-based rank of the chunk in the static leg, None when static missed it.
    leg_vec: int | None
    #: 1-based rank in the transient BM25 leg, or None. None is NOT "no lexical
    #: match": read it with the run's lexical_state before concluding a miss.
    leg_lex: int | None
    #: The DECIDING leg's score: the judge's under `static+rerank`, the potion
    #: cosine under `static-only`. None when no vector leg saw the chunk.
    cosine: float | None
    #: Which model produced `cosine`: `"rerank"` | `"rerank_cosine"` |
    #: `"static"`. Same key, two provenances -- this field disambiguates so a
    #: model swap between modes cannot read as a relevance delta.
    cosine_source: str
    #: Transient-FTS5 bm25 (negated, higher = better).
    bm25: float | None
    #: RRF bookkeeping. DO NOT THRESHOLD.
    rrf: float
    #: The hit's body, kept only for the final <= k results.
    body: str


@dataclass(frozen=True, slots=True)
class Outcome:
    """One `quick` run's verdict, ready to render."""

    mode: str
    judge: str | None
    #: The window locator that touched the order, None when `--locator off`.
    #: Emitted because a changed ORDER with no field naming the cause is an
    #: unattributable delta.
    locator: str | None
    est_seconds: float
    files: int
    suppressed_same_file: int
    results: tuple[QuickHit, ...]
    skips: Skips
    timings: QuickTimings
    #: The run-level verdict on the lexical leg, beside every hit's
    #: `legs.lexical` / `bm25` so those nulls are interpretable.
    lexical_state: str


def cap_paths(
    fused: Sequence[FusedHit],
    path_of: Callable[[int], str | None],
    cap: int,
) -> tuple[list[FusedHit], int]:
    """Strict per-file cap: keep at most `cap` rows per path and DROP the rest.

    Returns `(selected, dropped)`, where `dropped` is reported as
    `suppressed_same_file`. `cap == 0` disables the cap (identity).

    **Why `quick` uses this and `search` keeps `search.per_file_cap`.** They
    answer different questions. `search` ranks chunks of a persistent index and
    promises `k` rows; its backfill restores rows so recall never drops --
    correct there, because the caller asked for `k` and a distinct-file row is a
    recall guarantee. `quick` ranks chunks of a tree the caller has never seen
    and wants DISTINCT ANSWERS: a row it drops is a duplicate chunk of a file
    already in the list, so backfilling it spends a top-k slot on the same file
    the caller just read. Measured on the CoREB 1744-doc corpus: 71 of 1123
    queries had one doc id at two ranks inside a single top-10
    (`code_v202601_00015` at ranks 4 and 7) because one file's 2-3 chunks each
    took a slot -- exactly the distinct answers backfill pushes out.

    An unmappable id is kept (the caller surfaces it) and never consumes a
    file's budget, the same rule as `search.per_file_cap`.
    """
    if cap == 0:
        return list(fused), 0
    per_path: dict[str, int] = {}
    kept: list[FusedHit] = []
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
            # Dropped for good: no overflow list, no backfill (see above -- a
            # backfilled duplicate is the bug this exists to fix).
            suppressed += 1
    return kept, suppressed


#: `EGR_JUDGE_PER_FILE` -- the arm knob for E1.5. NOT a shipped default:
#: unset means the union reaches the judge unfiltered, which is today.
JUDGE_PER_FILE_ENV = "EGR_JUDGE_PER_FILE"
JUDGE_PER_FILE_MAX = 3


def judge_per_file_cap() -> int:
    """Read `EGR_JUDGE_PER_FILE`: chunks per file allowed into the JUDGE only.

    `0` (and unset) is the shipped behaviour and must stay byte-identical: the
    union is deduped by CHUNK id, never by file, so `dmesg.log`'s two chunks are
    both judged today (measured 2026-11-27). The E1.5 brief assumed one chunk
    per file reached the judge -- it does not; `cap_paths` runs after scoring
    (`assemble`), so a `1` here STAGES the brief's failure instead of fixing it.
    Kept because that arm is the measurement of what multi-chunk input is worth.

    A value outside 0..3 is a usage error, never a silent clamp.
    """
    raw = os.environ.get(JUDGE_PER_FILE_ENV, "").strip()
    if not raw:
        return 0
    try:
        cap = int(raw)
    except ValueError:
        raise CommandError(
            f"{JUDGE_PER_FILE_ENV} must be an integer 0..{JUDGE_PER_FILE_MAX}, got {raw!r}",
            hint=f"unset it, or set {JUDGE_PER_FILE_ENV}=1 to cap the judge at one chunk per file",
        ) from None
    if cap < 0 or cap > JUDGE_PER_FILE_MAX:
        raise CommandError(
            f"{JUDGE_PER_FILE_ENV} must be 0..{JUDGE_PER_FILE_MAX}, got {cap}",
            hint="0/unset keeps today's union; 1..3 cap the judge's chunks per file",
        )
    return cap


def judge_per_file(
    order: Sequence[int], path_of: Callable[[int], str | None], cap: int
) -> list[int]:
    """Keep at most `cap` chunks per path, in candidate order (`cap == 0` = identity).

    The survivor is the FIRST occurrence, i.e. the best static chunk -- exactly
    the pick the E1.5 brief describes. Falls out of the union order, so no score
    is recomputed and the judge's own ranking still decides between survivors.
    """
    if cap == 0:
        return list(order)
    per_path: dict[str, int] = {}
    kept: list[int] = []
    for idx in order:
        path = path_of(idx)
        if path is None:
            kept.append(idx)
            continue
        seen = per_path.get(path, 0)
        if seen < cap:
            per_path[path] = seen + 1
            kept.append(idx)
    return kept


#: `EGR_CONTEXT` -- the global text every `quick` leg sees. Unset/`off` is the
#: shipped behaviour and must stay byte-identical; `quick` persists nothing, so
#: this moves no index digest. `index`/`search` need their own arm, not this one.
CONTEXT_ENV = "EGR_CONTEXT"
CONTEXT_MODES = ("off", "path", "path+title")
#: Above this many characters the path line keeps only its last two components
#: (`a/b/very/deep/file.rs` -> `deep/file.rs`). 60 is where a deep tree's
#: directories start spending the judge's 110-word slice on themselves.
CONTEXT_PATH_MAX = 60


def context_mode() -> str:
    """Read `EGR_CONTEXT`: `off` | `path` | `path+title`. Bad values are usage errors."""
    raw = os.environ.get(CONTEXT_ENV, "").strip()
    if not raw:
        return "off"
    if raw not in CONTEXT_MODES:
        raise CommandError(
            f"{CONTEXT_ENV} must be one of {', '.join(CONTEXT_MODES)}, got {raw!r}",
            hint="leave it unset for today's output, or set EGR_CONTEXT=path "
            "(or path+title) to prepend that line to the static, FTS and judge text",
        )
    return raw


def context_text(body: str, path: str, root: str, mode: str) -> str:
    """THE builder for leg input: `body` with the context prefix for `mode`.

    One function so the static embedder, the FTS5 rows and the judge slice
    cannot drift. The prefix is the ROOT-RELATIVE path, never the absolute one
    (a deep checkout would spend chunk tokens on `/media/ray/data/scratch/...`).
    `off` returns `body` itself, so the shipped path is byte-identical.
    """
    if mode == "off":
        return body
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    if len(rel) > CONTEXT_PATH_MAX:
        rel = "/".join(rel.split("/")[-2:])
    lines = [rel]
    if mode == "path+title":
        lines.append(Path(path).stem)
    return "\n".join(lines) + "\n" + body


def assemble(
    *,
    chunks: Sequence[QuickChunk],
    static_hits: Sequence[tuple[int, float]],
    bm25_hits: Sequence[tuple[int, float]],
    plan: Plan,
    fts_q: str,
    k: int,
    est_chunks: float,
    per_file: int = DEFAULT_PER_FILE,
    rerank: Rerank | None = None,
    skips: Skips | None = None,
    timings: QuickTimings | None = None,
    locator: str | None = None,
) -> Outcome:
    """Union -> cap -> truncate, from already-scored legs.

    `static_hits` / `bm25_hits` are `(id, score)` pairs with a **1-based** id =
    chunk index + 1, in descending score order (the leg's own rank order).
    `est_chunks` is the pass-1 census projection, not `len(chunks)` -- the
    emitted `est_seconds` has always been a projection of the walk, and
    recomputing it from the real count would silently move a reported number.

    Order of operations is the behaviour; see the module docstring.
    """
    rr = rerank or Rerank()
    if rr.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {rr.mode!r}")

    # ---- union with per-leg quotas (NOT fused-then-cut) -------------------
    # Static first and UNCAPPED, then BM25 only while the union is short, then
    # one truncation. The asymmetry is the oracle's: with `--static-depth 40
    # --union-cap 28` the static leg overfills and the truncation is what cuts
    # it, so a BM25 hit can never displace a static one.
    seen: set[int] = set()
    order: list[int] = []
    for cid, _score in static_hits:
        idx = cid - 1
        if idx not in seen:
            seen.add(idx)
            order.append(idx)
    for cid, _score in bm25_hits:
        idx = cid - 1
        fresh = idx not in seen
        seen.add(idx)
        if fresh and len(order) < plan.union_cap:
            order.append(idx)
    del order[plan.union_cap :]

    # RRF bookkeeping for parser parity; only the id -> hit map is consumed.
    # Never sorted, never used to order output.
    fused = rrf_weighted(list(static_hits), list(bm25_hits), max(len(chunks), 1))
    rrf_of: dict[int, FusedHit] = {h.id: h for h in fused}
    bm25_of: dict[int, float] = dict(bm25_hits)
    static_of: dict[int, float] = dict(static_hits)

    # ---- the judge's order replaces the union's --------------------------
    if plan.rerank and rr.order:
        order = list(rr.order)

    hits_final: list[FusedHit] = []
    for idx in order:
        found = rrf_of.get(idx + 1)
        if found is None:
            found = FusedHit(id=idx + 1, rrf=0.0, leg_vec=None, leg_lex=None)
        hits_final.append(found)

    def path_of(cid: int) -> str | None:
        chunk = chunks[cid - 1] if 0 < cid <= len(chunks) else None
        return chunk.path if chunk is not None else None

    kept, suppressed_same_file = cap_paths(hits_final, path_of, per_file)

    results: list[QuickHit] = []
    for hit in kept[:k]:
        idx = hit.id - 1
        chunk = chunks[idx]
        reranked = rr.scores.get(idx)
        cosine = reranked if reranked is not None else static_of.get(hit.id)
        # Provenance for `cosine` under the same key: a model swap must never
        # read as a relevance delta, and a logit must never be read as a cosine.
        cosine_source = (rr.judge_source or "rerank") if reranked is not None else "static"
        results.append(
            QuickHit(
                path=chunk.path,
                line=chunk.line,
                line_end=chunk.line_end,
                leg_vec=hit.leg_vec,
                leg_lex=hit.leg_lex,
                cosine=cosine,
                cosine_source=cosine_source,
                bm25=bm25_of.get(hit.id),
                rrf=hit.rrf,
                body=chunk.body,
            )
        )

    # `est_seconds` describes the work THIS run decided to do, so it is
    # recomputed from the actual mode: a stub judge that skipped the rerank must
    # not carry the plan's flat ~1.5 s rerank term (measured before this fix: a
    # stub run reported est_seconds 1.5 for work that never ran).
    est = projected_seconds(est_chunks, rr.mode == MODE_RERANK, plan.union_cap)
    return Outcome(
        mode=rr.mode,
        judge=rr.judge,
        locator=locator,
        est_seconds=est,
        files=len({r.path for r in results}),
        suppressed_same_file=suppressed_same_file,
        results=tuple(results),
        skips=skips or Skips(),
        timings=timings or QuickTimings(),
        lexical_state=lexical_state(plan, fts_q),
    )


def _wire(value: float | None, places: int) -> object:
    """Render a float at the wire's precision (`{:.4}` / `{:.6}` / `{:.2}`).

    Same helper shape as `search._wire`: the oracle emits fixed decimal places,
    and a raw float would put 17 digits on the wire.
    """
    if value is None:
        return None
    # Fixed, not float: the value is right either way, but the TEXT has to carry
    # the oracle's decimal places or a byte diff reads as a ranking change.
    from .jsonout import Fixed

    return Fixed(value, places)


def to_json(
    outcome: Outcome,
    *,
    query: str,
    k: int,
    detail: str = "paths",
) -> dict[str, object]:
    """The `quick --json` envelope, in the oracle's key order.

    Top level: `query, k, mode, locator, judge, est_seconds, files,
    suppressed_same_file, skipped, results, timings_ms`. A result row:
    `rank, path, line, line_end, legs{vector, lexical, lexical_state}, cosine,
    cosine_source, bm25, bm25_state, rrf`, then `match` at `--detail snippet`
    or `body` at `full` -- never both, and in that position.

    `match` is a term locator (`synthetic: false`) ONLY when the lexical leg
    supported the hit; a judge- or static-scored hit whose BODY contains a query
    token reports `occurrence` with a real line, and a hit with no shared token
    reports `preview`. The token is not why the hit ranked, which is why that
    middle state is not called `term`.
    """
    detail = parse_detail(detail)
    if outcome.lexical_state not in LEXICAL_STATES:
        raise ValueError(f"lexical state must be one of {LEXICAL_STATES}")
    tokens = fts_tokens(query) if detail == "snippet" else []
    rows: list[dict[str, object]] = []
    state = outcome.lexical_state
    for rank, hit in enumerate(outcome.results, start=1):
        row: dict[str, object] = {
            "rank": rank,
            "path": hit.path,
            "line": hit.line,
            "line_end": hit.line_end,
            "legs": {
                "vector": hit.leg_vec,
                "lexical": hit.leg_lex,
                "lexical_state": state,
            },
            "cosine": _wire(hit.cosine, 4),
            "cosine_source": hit.cosine_source,
            "bm25": _wire(hit.bm25, 4),
            "bm25_state": state,
            "rrf": _wire(hit.rrf, 6),
        }
        if detail == "snippet":
            m = snippet_for(
                hit.body,
                hit.line,
                tokens,
                leg_lexical=hit.leg_lex is not None,
                allow_occurrence=True,
            )
            row["match"] = {
                "line": m.line,
                "text": m.text,
                "synthetic": m.synthetic,
                "locator": str(m.locator),
                "quote": m.quote,
                "quote_truncated": m.quote_truncated,
            }
        elif detail == "full":
            row["body"] = hit.body
        rows.append(row)
    return {
        "query": query,
        "k": k,
        "mode": outcome.mode,
        "locator": outcome.locator,
        "judge": outcome.judge,
        "est_seconds": _wire(outcome.est_seconds, 2),
        "files": outcome.files,
        "suppressed_same_file": outcome.suppressed_same_file,
        "skipped": outcome.skips.as_json(),
        "results": rows,
        "timings_ms": outcome.timings.as_json(),
    }
