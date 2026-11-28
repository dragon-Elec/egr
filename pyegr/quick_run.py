"""The model-dependent half of `quick`: walk, static leg, BM25 leg, judge.

`pyegr.quick` owns the decision-and-assembly layer (union, per-file cap,
envelope) and needs no model. This module is the driver that feeds it, in the
oracle's order (`src/quick/mod.rs`):

1. pass-1 census over the tree, refusing on time/bytes before any body is read;
2. pass-2 walk + chunk, keeping the skip counters the JSON reports;
3. potion static scores for EVERY chunk, over the daemon, paged at 64 rows;
4. a transient in-memory FTS5 leg when the router's quota is non-zero;
5. `slice_words`, then one batched judge call (hs1 via `Score`, or the
   configured embedder's cosine as the rollback arm);
6. `quick.assemble` + `quick.to_json`.

Two boundaries this module keeps:

* **A model is never loaded here, but a table can be.** The static leg is
  `Embed` over the daemon by default; under `--no-daemon` it is the potion
  table gather in this process (`pyegr/potion.py`) — the same static model Rust
  loads in-process, and a 16 MB table, not a session. The judge is `Score` over
  the daemon, or one `egr-gpu --oneshot` child per call when no socket may be
  used (`pyegr/oneshot.py`). A missing daemon is a typed error naming the
  socket, never a silent in-process load.
* **The oracle's float arithmetic.** The static score is a SEQUENTIAL f32 dot
  of the query vector and a graph-normalized row, and the query vector is
  re-normalized sequentially (`src/quick/slice.rs`). numpy's pairwise sum
  lands on the other side of a rounding boundary often enough to move a
  printed cosine, so the accumulation order is part of the port.
"""

from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, TextIO

import numpy as np
import numpy.typing as npt

from . import ceremony, locator as locator_mod, walk
from .budget import Refusal
from .ceremony import Kind
from .chunker import chunk, chunk_max_chars
from .context_text import context_plan, leg_texts
from .symbol_header import FileScopes, header_mode
from .daemon import Daemon, DaemonError, DaemonProtocol, DaemonUnavailable
from .errors import CommandError
from .identity import IdentityError, model_id_for
from .models_root import ModelsRootError, models_root
from .index_embed import servable_choice
from .oneshot import OneshotScorer
from .potion import POTION_PREFIX, LocalStaticEmbedder
from .quick import (
    MODE_RERANK,
    QuickChunk,
    QuickTimings,
    Rerank,
    Skips,
    assemble,
    judge_per_file,
    judge_per_file_cap,
    slice_words,
    to_json,
)
from .route import UNION_CAP, Overrides, Plan, plan_with
from .search import fts_query, lexical_hits
from .wire import EmbedKind, EmbedReply, PingReply, ScoreReply

#: The static filter's registry prefix lives with its local implementation;
#: the daemon advertises the model under the same name (`Role::Static`).
#: The rerank unit's registry prefix (`Role::Scorer`), never an index embedder.
HS1_PREFIX = "hs-rerank-1"
#: `potion::POTION_BATCH_ROWS`: rows per forward. Paging at the DAEMON is what
#: turns 900 chunks into 15 round trips instead of 900.
STATIC_BATCH_ROWS = 64

_DETAIL_NAMES = ("paths", "snippet", "full")


@dataclass(frozen=True, slots=True)
class RunOptions:
    """Everything `quick` resolved at the CLI boundary, already validated."""

    query: str
    target: Path
    k: int
    detail: str
    per_file: int
    fast: bool
    slice_words: int
    static_depth: int | None
    bm25_quota: int | None
    union_cap: int | None
    judge: str
    judge_explicit: bool
    locator: str
    no_ignore: bool
    budget_seconds: float
    max_bytes: int
    embedder: str | None
    quiet: bool
    #: `--no-daemon`: no socket at all — the static filter is the local table
    #: gather (`pyegr/potion.py`) and every judge call is one
    #: `egr-gpu --oneshot` child (`pyegr/oneshot.py`).
    no_daemon: bool = False
    #: An explicit `--infer-runtime`: a PIN on the seat, never a default. `None`
    #: leaves hs1 to the daemon's own judge resolver (GPU when usable).
    infer_runtime: str | None = None


@dataclass(frozen=True, slots=True)
class JudgeSeat:
    """The model that will order the candidates, as `quick.assemble` needs it.

    `kind == "none"` is the stub arm: the oracle SKIPS the rerank for a
    non-semantic judge (hash noise can only reorder away good static hits), so
    the run reports `mode: "static-only"` and `judge: null`.
    """

    kind: str  # "hs1" | "embedder" | "none"
    model_id: str
    dim: int
    name: str


class EmbedTransport(Protocol):
    """The one daemon call the static leg needs.

    Narrower than `Daemon` so a test can page-count without a socket; `Daemon`
    satisfies it structurally.
    """

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: EmbedKind = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> EmbedReply: ...


class ScoreTransport(Protocol):
    """The one daemon call the hs1 judge needs (same reason as above)."""

    def score(
        self,
        query: str,
        documents: tuple[str, ...] | list[str],
        *,
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> ScoreReply: ...


def _ms_since(start: float) -> int:
    """Truncating milliseconds, as `Instant::elapsed().as_millis()`."""
    return int((time.perf_counter() - start) * 1000)


def _refused(exc: Refusal) -> CommandError:
    """A budget/memory gate is a command failure with its own actionable hint.

    The oracle wraps `quick`'s body in `context("quick failed")`, so the JSON
    message carries that prefix while the hint stays the gate's remedy.
    """
    return CommandError(f"quick failed: {exc.message}", hint=exc.hint)


def _daemon_failure(exc: DaemonError, *, doing: str) -> CommandError:
    return CommandError(f"{doing}: {exc.message}", hint=exc.hint)


def _normalize(v: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Unit-normalize with SEQUENTIAL f32 accumulation (`slice::normalize`)."""
    acc = np.float32(0.0)
    for x in v:
        acc = np.float32(acc + np.float32(x * x))
    norm = np.float32(np.sqrt(acc))
    if norm > 0.0:
        return (v / norm).astype(np.float32, copy=False)
    return v


def _dot(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> float:
    """`slice::dot`: sequential f32 multiply-accumulate, not a BLAS dot."""
    if a.shape[0] != b.shape[0]:
        raise DaemonProtocol(
            f"vector width mismatch {a.shape[0]} != {b.shape[0]}",
            hint="the daemon answered a mixed-width vector; restart it and retry",
        )
    acc = np.float32(0.0)
    for x, y in zip(a, b):
        acc = np.float32(acc + np.float32(np.float32(x) * np.float32(y)))
    return float(acc)


# ---------------------------------------------------------------------------
# daemon: identity of the two seats
# ---------------------------------------------------------------------------


def _potion_row(ping: PingReply) -> tuple[str, int] | None:
    """`(model_id, dim)` for the static filter on the runtime `quick` uses.

    The static seat is ort: an index's vectors are not runtime-keyed, and the
    oracle's static leg has never had a GPU arm.
    """
    for row in ping.servable:
        if row.runtime == "ort" and row.model_id.startswith(POTION_PREFIX):
            return row.model_id, int(row.dim)
    return None


def _potion_seat(ping: PingReply, socket_path: Path) -> tuple[str, int]:
    """The static filter's `(model_id, dim)`, or a refusal naming what IS there.

    There is no in-process potion fallback in this front end, so a daemon that
    does not advertise the model is a hard stop, never a shorter candidate set.
    """
    row = _potion_row(ping)
    if row is None:
        labels = ", ".join(ping.servable_labels()) or "(none advertised)"
        raise CommandError(
            f"quick needs the '{POTION_PREFIX}' static filter and the daemon at "
            f"{socket_path} does not advertise it (advertises: {labels})",
            hint="start the potion-capable daemon, or run the Rust oracle",
        )
    return row


def _hs1_dir() -> Path:
    """``EGR_HS1_DIR`` if set, else ``<models root>/hs-rerank-1``."""
    raw = os.environ.get("EGR_HS1_DIR")
    return Path(raw) if raw else models_root() / "hs-rerank-1"


def _hs1_model_id() -> str | None:
    """The judge's hashed identity, or `None` when its artifacts are absent.

    `identity_hs1` hashes the ONNX GRAPH and the tokenizer, not the 160 MB
    external-data blob: the graph pins the weights and hashing the blob on
    every `quick` would cost more than the rerank.
    """
    try:
        return model_id_for(_hs1_dir(), "model.onnx", "tokenizer.json", HS1_PREFIX)
    except (IdentityError, ModelsRootError):
        return None


def _hs1_missing() -> list[str]:
    directory = _hs1_dir()
    return [
        str(directory / name)
        for name in ("model.onnx", "model.onnx.data", "tokenizer.json")
        if not (directory / name).is_file()
    ]


def _embedder_backend(opts: RunOptions) -> str:
    """The `--judge embedder` backend: flag, then env, then the shipped default."""
    return opts.embedder or os.environ.get("EGR_EMBEDDER") or "f2llm"


def _judge_seat(
    ping: PingReply | None, opts: RunOptions, *, err: TextIO
) -> JudgeSeat:
    """Resolve the stage-2 model, including the hs1 -> embedder fallback.

    The fallback is the oracle's `judge::open_with`: an UNSTAGED hs1 with no
    explicit `--judge` downgrades to the configured embedder with one stderr
    line; an explicit `--judge hs1` fails naming the missing files.

    Under `--no-daemon` there is no served embedder to fall back TO — the
    one-shot child answers Score only — so hs1 is the only seat a daemon-free
    run can hold, and an unstaged hs1 is refused instead of downgraded.
    """
    if opts.no_daemon:
        if opts.judge != "hs1":
            raise CommandError(
                "--no-daemon cannot serve --judge embedder: `egr-gpu --oneshot` answers "
                "Score only, and this front end has no in-process embedder",
                hint="start a daemon (`egr serve --detach`), or drop --judge embedder",
            )
        hid = _hs1_model_id()
        if hid is not None:
            return JudgeSeat("hs1", hid, 0, HS1_PREFIX)
        try:
            missing = ", ".join(_hs1_missing())
        except ModelsRootError:
            missing = "no models directory (set EGR_MODELS_DIR)"
        raise CommandError(
            f"--no-daemon needs the hs1 judge and its artifacts are missing: {missing}",
            hint="stage models/hs-rerank-1/ (model.onnx + model.onnx.data + "
            "tokenizer.json), or drop --no-daemon so a daemon can serve the judge",
        )
    if ping is None:
        # Every non-`--no-daemon` caller has a ping; this guards a wiring change
        # rather than a user-reachable state.
        raise CommandError(
            "quick resolved a judge seat with no daemon ping",
            hint="report this; the daemon path must ping before resolving a seat",
        )
    if opts.judge == "hs1":
        hid = _hs1_model_id()
        if hid is not None:
            return JudgeSeat("hs1", hid, 0, HS1_PREFIX)
        try:
            missing = ", ".join(_hs1_missing())
        except ModelsRootError:
            # No models directory at all. An explicit request must say that;
            # the default judge still falls back, as it does for a staged tree
            # without hs1.
            if opts.judge_explicit:
                raise
            missing = None
        if opts.judge_explicit:
            raise CommandError(
                "--judge hs1 was requested but its artifacts are missing: "
                f"{missing} — stage models/hs-rerank-1/ (model.onnx + "
                "model.onnx.data + tokenizer.json), or run with --judge embedder "
                "to score with the configured embedder's cosine"
            )
        if not opts.quiet:
            if missing is not None:
                reason = f"missing {missing}."
            else:
                reason = "no models directory (set EGR_MODELS_DIR)."
            err.write(
                "note: the default judge (hs1) is not staged — "
                f"{reason} Falling back to `--judge embedder` (f2llm cosine). "
                "Stage models/hs-rerank-1/ for the measured-better judge.\n"
            )
    backend = _embedder_backend(opts)
    if backend == "stub":
        # `CosineJudge::semantic()` is false for a stub id: the oracle skips
        # the rerank rather than ordering by hash noise.
        if not opts.quiet:
            err.write(
                "note: judge is stub-256 (no semantic model) — ranking by the "
                "static leg only\n"
            )
        return JudgeSeat("none", "stub-256", 0, "stub-256")
    chosen = servable_choice(backend, ping, opts.infer_runtime or "ort")
    if chosen is None:
        labels = ", ".join(ping.servable_labels()) or "(none)"
        raise CommandError(
            f"daemon serves no '{backend}' on runtime 'ort' for --judge embedder "
            f"(advertises: {labels})",
            hint="start a daemon for that model, or pass --judge hs1",
        )
    model_id, dim = chosen
    model_id = str(model_id)
    return JudgeSeat("embedder", model_id, int(dim), model_id)


# ---------------------------------------------------------------------------
# pass 2 and the legs
# ---------------------------------------------------------------------------


def _retain(
    target: Path, opts: RunOptions, header: str = "off"
) -> tuple[list[QuickChunk], walk.FileStats]:
    """Pass 2: walk, read, chunk, and count every skip exactly once.

    `header` is the resolved `EGR_HEADER` mode. The tree is parsed ONCE per file
    and each chunk's chain is taken from its start line, so a 900-file corpus
    pays one parse per file, not one per chunk. `off` never imports tree-sitter.
    """
    stats = walk.FileStats()
    chunks: list[QuickChunk] = []
    for path in walk.collect_files(target, target, stats, opts.no_ignore):
        loaded = walk.indexable(path, stats)
        if loaded is None:
            continue
        text, _meta = loaded
        scopes = FileScopes.open(text, str(path))[0] if header != "off" else None
        imports = header == "symbol+imports"
        for c in chunk(text):
            chain = ""
            if scopes is not None:
                chain = scopes.chain(c.start_line, c.text, imports=imports).text
            chunks.append(
                QuickChunk(
                    path=str(path),
                    line=c.start_line,
                    line_end=c.end_line,
                    body=c.text,
                    header=chain,
                )
            )
    return chunks, stats


def _static_scores(
    daemon: EmbedTransport,
    model_id: str,
    dim: int,
    query: str,
    texts: list[str],
) -> list[tuple[int, float]]:
    """Score every chunk, one paged embed request per 64 rows.

    `texts` is already `context_text`-shaped by the caller (one builder, three
    legs); this function must not add its own prefix or the legs drift.
    Returns `(chunk index, cosine)`. The daemon's graph output is already
    L2-normalized, so the score is a dot with the normalized query.
    """
    qrow = daemon.embed([query], kind="query", model_id=model_id, runtime="ort")
    if qrow.truncated:
        raise CommandError(
            f"the static filter cut the query at its token cap "
            f"({qrow.truncated} text) — refusing to rank a shortened query",
            hint="shorten the query, or run the Rust oracle",
        )
    qv = _normalize(np.asarray(qrow.vectors[0], dtype=np.float32).reshape(-1))
    scored: list[tuple[int, float]] = []
    for start in range(0, len(texts), STATIC_BATCH_ROWS):
        page = texts[start : start + STATIC_BATCH_ROWS]
        reply = daemon.embed(
            page,
            kind="document",
            model_id=model_id,
            runtime="ort",
        )
        if reply.truncated:
            raise CommandError(
                f"the static filter cut {reply.truncated} chunk(s) at a token "
                f"cap — potion has no cap, so this daemon is misconfigured",
                hint="restart the daemon from the potion-capable binary",
            )
        if reply.dim != dim:
            raise DaemonProtocol(
                f"daemon answered dim {reply.dim}, expected {dim} for {model_id}",
                hint="stop the daemon (`egr serve --stop`) and retry",
            )
        for slot, row in enumerate(reply.vectors):
            v = np.asarray(row, dtype=np.float32).reshape(-1)
            scored.append((start + slot, _dot(v, qv)))
    return scored


def _union_order(
    static_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    union_cap: int,
) -> list[int]:
    """The candidate order the judge sees: static first, BM25 while short.

    Same loop as `quick.assemble` (static uncapped, BM25 only while the union
    is short, one truncation). It lives here because the judge must be handed
    the union BEFORE `assemble` runs; `tests/test_quick_run.py` pins the two
    implementations to the same order.
    """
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
        if fresh and len(order) < union_cap:
            order.append(idx)
    del order[union_cap:]
    return order


def _build_fts(chunks: list[QuickChunk], texts: list[str]) -> sqlite3.Connection:
    """The transient BM25 leg, in `:memory:` and discarded at exit.

    `texts` is the same `context_text` string the static leg embeds, so
    EGR_CONTEXT=path is searchable lexically too; `chunks.path` stays in the
    attribution table and the indexed column is still `body`, as before.

    The schema (including the `chunks` table `lexical_hits` JOINs) and the
    `porter unicode61` tokenizer are copied from `src/quick/fts.rs`; rowids are
    1-based chunk ordinals, the same convention the static leg uses.
    """
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='porter unicode61')"
    )
    conn.execute(
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, "
        "start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, mtime INTEGER NOT NULL, "
        "size INTEGER NOT NULL, hash TEXT NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO chunks(id,path,start_line,end_line,mtime,size,hash) "
        "VALUES (?,?,?,?,0,0,'')",
        [(i + 1, c.path, c.line, c.line_end) for i, c in enumerate(chunks)],
    )
    conn.executemany(
        "INSERT INTO chunks_fts(rowid, body) VALUES (?,?)",
        [(i + 1, text) for i, text in enumerate(texts)],
    )
    return conn


def _rank_by(order: list[int], scores: list[float]) -> list[int]:
    """Reorder chunk indexes by score descending; ties keep the union order.

    `sort_by` in Rust is stable and the union order is deterministic, so a
    Python stable sort over slots is the same permutation.
    """
    slots = sorted(range(len(order)), key=lambda slot: -scores[slot])
    return [order[slot] for slot in slots]


def _score_hs1(
    daemon: ScoreTransport,
    seat: JudgeSeat,
    query: str,
    slices: list[str],
    runtime: str | None,
) -> tuple[list[float], int]:
    """One batched `Score` request; returns `(logits, round-trip ms)`.

    `runtime` is `None` unless the caller passed `--infer-runtime`; the daemon
    owns the default (its judge resolver picks the GPU when usable).
    """
    started = time.perf_counter()
    reply = daemon.score(query, slices, model_id=seat.model_id, runtime=runtime)
    elapsed = _ms_since(started)
    if reply.truncated:
        raise CommandError(
            f"judge `{seat.name}` cut {reply.truncated} text(s) at the token cap "
            "it was started with — refusing to rank a truncated query or slice",
            hint="shorten the query or lower --rerank-slice-words",
        )
    # Cast to f32: the daemon writes each logit as Rust's shortest round-trip
    # decimal for an f32, and the oracle RENDERS that f32 at 4 places. Parsing
    # the decimal as f64 leaves a value up to ~3.6e-8 away from the f32, which
    # lands on the other side of an exact 5e-5 midpoint and prints a different
    # 4th decimal (measured: -7.22615 -> binary -7.2262, port -7.2261).
    return [float(np.float32(s)) for s in reply.scores], elapsed


def _score_embedder(
    daemon: EmbedTransport,
    seat: JudgeSeat,
    query: str,
    pairs: list[tuple[QuickChunk, str]],
    runtime: str,
) -> tuple[list[float], int]:
    """The rollback judge: one `[query] + all pair texts` embed, then cosines.

    `CosineJudge::score` sends the batch in ONE call and normalizes only the
    query; the documents carry their own graph/ceremony normalization. Under
    `maxsim-rrf` `pairs` carries a second entry per windowed candidate, so the
    batch is longer than the candidate count — the same shape the hs1 arm sends.
    """
    kind = Kind.from_model_id(seat.model_id)
    task = os.environ.get("EGR_QUERY_TASK", "code retrieval")
    title = os.environ.get("EGR_DOC_TITLE", "file")
    texts = [ceremony.query(kind, task, query)]
    texts.extend(ceremony.document(kind, title, c.path, s) for c, s in pairs)
    started = time.perf_counter()
    reply = daemon.embed(texts, kind="document", model_id=seat.model_id, runtime=runtime)
    elapsed = _ms_since(started)
    if reply.truncated:
        raise CommandError(
            f"judge `{seat.name}` cut {reply.truncated} text(s) at a token cap — "
            "refusing to rank a truncated query or slice",
            hint="shorten the query or lower --rerank-slice-words",
        )
    qv = _normalize(np.asarray(reply.vectors[0], dtype=np.float32).reshape(-1))
    scores = [
        _dot(np.asarray(row, dtype=np.float32).reshape(-1), qv)
        for row in reply.vectors[1:]
    ]
    return scores, elapsed


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------


def run(opts: RunOptions, *, err: TextIO) -> dict[str, object]:
    """Execute one `quick` run and return its `--json` document."""
    started = time.perf_counter()
    timings = QuickTimings()

    if opts.detail not in _DETAIL_NAMES:
        raise CommandError(f"--detail must be paths, snippet or full (got '{opts.detail}')")

    # Read both context knobs before the walk: a typo is a usage error, not
    # 10 s of census followed by one.
    ctx = context_plan()
    hdr = header_mode()

    try:
        target = walk.canonical(opts.target)
    except walk.WalkError as exc:
        raise CommandError(
            str(exc).split(" (os error")[0] + " — check the path exists and is readable",
            hint="check the path exists and is readable",
        ) from exc

    # ---- pass 1: census, nothing retained --------------------------------
    gate_union_cap = opts.union_cap if opts.union_cap is not None else UNION_CAP
    try:
        census = walk.census(
            target,
            no_ignore=opts.no_ignore,
            budget_remaining=opts.budget_seconds,
            max_bytes=opts.max_bytes,
            rerank=not opts.fast,
            union_cap=gate_union_cap,
        )
        walk.refuse_empty(census)
    except Refusal as exc:
        raise _refused(exc) from exc
    except walk.WalkError as exc:
        raise CommandError(str(exc)) from exc

    # ---- pass 2: retain + chunk ------------------------------------------
    t = time.perf_counter()
    chunks, stats = _retain(target, opts, hdr)
    timings = replace(timings, walk=_ms_since(t))
    if not chunks:
        raise CommandError(
            "quick failed: no text chunks survived the read pass "
            f"({census.files} files walked, {stats.failed} failed)"
        )

    # EGR_CONTEXT/EGR_CONTEXT_LEGS: ONE builder, per-leg. The static embedder
    # and the FTS5 column share the list when both legs carry the prefix; the
    # judge re-applies the same builder to its SLICE (below), never to the body
    # before slicing. `off` is the identity on every leg.
    root = str(target)
    headers = [c.header for c in chunks] if hdr != "off" else None
    static_texts, fts_texts = leg_texts(
        ctx, chunks, root, headers, chunk_max_chars() if hdr != "off" else None
    )

    plan: Plan = plan_with(
        opts.query,
        fast=opts.fast,
        overrides=Overrides(
            static_depth=opts.static_depth,
            bm25_quota=opts.bm25_quota,
            union_cap=opts.union_cap,
        ),
        n_chunks=len(chunks),
    )

    # ---- models: a daemon, or one-shot children + the local static table ---
    # `--no-daemon` means NO socket: the static filter is the table gather in
    # this process and the judge is `egr-gpu --oneshot`, the two arms Rust uses
    # once `egr` stopped linking burn. The child is resolved BEFORE the 16 MB
    # table is read: with no `egr-gpu` there is no judge at all, and that
    # refusal names the variable that fixes it.
    ping: PingReply | None = None
    judge_transport: ScoreTransport | None = None
    #: Where an Embed goes: the local table under `--no-daemon`, the daemon
    #: otherwise. The cosine judge shares it with the static leg — the same
    #: model call path, so one variable cannot disagree with itself.
    embed_transport: EmbedTransport
    if opts.no_daemon:
        if plan.rerank and opts.judge == "hs1":
            judge_transport = OneshotScorer.open(HS1_PREFIX)
        local = LocalStaticEmbedder.open()
        potion_id, potion_dim = local.model_id, local.dim
        embed_transport = local
    else:
        daemon = Daemon.default()
        # Attach if one answers, else start one: the Rust front end has always
        # done this, and `quick` on a cold machine must not be a refusal.
        try:
            daemon.ensure_running()
            ping = daemon.ping()
        except DaemonUnavailable as exc:
            raise CommandError(
                f"no daemon for `quick`: {exc.message}",
                hint="start one with `egr serve --detach`, or pass --no-daemon to run "
                "the judge in an `egr-gpu --oneshot` child",
            ) from exc
        except DaemonError as exc:
            raise CommandError(exc.message, hint=exc.hint) from exc

        potion_id, potion_dim = _potion_seat(ping, daemon.socket_path)
        embed_transport = daemon
        judge_transport = daemon

    # ---- static leg -------------------------------------------------------
    t = time.perf_counter()
    try:
        scored = _static_scores(
            embed_transport, potion_id, potion_dim, opts.query, static_texts
        )
    except DaemonError as exc:
        raise _daemon_failure(exc, doing="static filter failed") from exc
    timings = replace(timings, static=_ms_since(t))
    depth = min(plan.static_depth, len(scored))
    ranked = sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:depth]
    static_hits: list[tuple[int, float]] = [(idx + 1, score) for idx, score in ranked]

    # ---- transient BM25 leg ----------------------------------------------
    t = time.perf_counter()
    fts_q = fts_query(opts.query)
    bm25_hits: list[tuple[int, float]] = []
    if plan.bm25_quota > 0:
        conn = _build_fts(chunks, fts_texts)
        try:
            bm25_hits = lexical_hits(conn, fts_q, plan.bm25_quota)
        finally:
            conn.close()
    timings = replace(timings, fts=_ms_since(t))

    order = _union_order(static_hits, bm25_hits, plan.union_cap)
    # E1.5 knob: cap chunks per file in the JUDGE's input only (0/unset = the
    # shipped union, untouched). The final --per-file cap still runs in
    # `assemble` after scoring, so this can only remove candidates from the
    # judge, never change the cap's meaning.
    order = judge_per_file(
        order, lambda i: chunks[i].path, judge_per_file_cap() if plan.rerank else 0
    )
    slices = [slice_words(chunks[i].body, opts.slice_words) for i in order]

    # ---- stage 2: judge order, with the locator's ranking arms -----------
    t = time.perf_counter()
    rerank = Rerank()
    if plan.rerank:
        try:
            seat = _judge_seat(ping, opts, err=err)
        except DaemonError as exc:
            raise _daemon_failure(exc, doing="judge resolution failed") from exc
        if seat.kind == "hs1" and opts.no_daemon and not opts.quiet:
            # Named, because the cost is the reason this is not the default: a
            # child pays the load the daemon does not.
            err.write(
                f"judge: {seat.name} (one-shot child — the load is paid by this run; "
                "drop --no-daemon or run `egr serve --detach` to keep it warm)\n"
            )
        if seat.kind != "none" and order:
            # The locator pass runs BEFORE judging: under `pick` the located
            # window decides which TEXT each windowed candidate is judged on,
            # and under `maxsim-rrf` the window text is judged as a SECOND pair.
            # `off` never opens the table, so the shipped path is unchanged.
            t_loc = time.perf_counter()
            if opts.locator == "off":
                located = locator_mod.LocatorRun.empty(len(order))
            else:
                located = locator_mod.run(
                    opts.query,
                    chunks,
                    order,
                    mode=opts.locator,
                    quiet=opts.quiet,
                    err=err,
                )
            timings = replace(timings, locator=_ms_since(t_loc))

            # Judge text per slot. `pick` REPLACES the head slice with the
            # located window when the candidate is windowed; `maxsim-rrf` keeps
            # the head slice and appends the window as one more pair.
            pairs: list[tuple[QuickChunk, str]] = []
            for slot, idx in enumerate(order):
                picked = located.pick_text[slot]
                text = (
                    picked
                    if opts.locator == "pick" and picked is not None
                    else slice_words(chunks[idx].body, opts.slice_words)
                )
                pairs.append((chunks[idx], text))
            # (chunk id, index in `pairs`) for each located window judged as a
            # SECOND text. The chunk id is captured HERE, before the judge sort
            # below permutes `order`; keying the fuse by position credits a
            # candidate with another candidate's window score.
            second: list[tuple[int, int]] = []
            if opts.locator == "maxsim-rrf":
                for slot, picked in enumerate(located.pick_text):
                    if picked is not None:
                        second.append((order[slot], len(pairs)))
                        pairs.append((chunks[order[slot]], picked))
            slices = [
                ctx.text("judge", text, chunk.path, root)
                for chunk, text in pairs
            ]
            try:
                if seat.kind == "hs1":
                    if judge_transport is None:
                        # Unreachable through argv (the child is resolved for
                        # exactly this case), kept so a wiring change cannot
                        # score nothing and call it a rerank.
                        raise CommandError(
                            "quick resolved an hs1 judge with no transport for "
                            "--no-daemon",
                            hint="report this; --no-daemon must resolve the one-shot "
                            "child whenever a rerank is planned",
                        )
                    scores, judge_ms = _score_hs1(
                        judge_transport, seat, opts.query, slices, opts.infer_runtime
                    )
                    source = "rerank"
                else:
                    scores, judge_ms = _score_embedder(
                        embed_transport,
                        seat,
                        opts.query,
                        pairs,
                        opts.infer_runtime or "ort",
                    )
                    source = "rerank_cosine"
            except DaemonError as exc:
                raise _daemon_failure(exc, doing="judge failed") from exc
            if len(scores) != len(pairs):
                raise DaemonProtocol(
                    f"judge `{seat.name}` returned {len(scores)} scores for "
                    f"{len(pairs)} pairs ({len(order)} candidates)",
                    hint="this is a daemon bug; restart it and retry",
                )
            ordered = _rank_by(order, scores[: len(order)])
            # `maxsim-rrf`: fuse the head-slice order with the LOCATED-WINDOW
            # judge order. Both legs are judge outputs — that is the measured
            # arm; fusing the raw static MaxSim score measured worse.
            if opts.locator == "maxsim-rrf" and second:
                window_score = {
                    chunk_id: scores[len(order) + k]
                    for k, (chunk_id, _idx) in enumerate(second)
                }
                if not opts.quiet:
                    err.write(
                        f"locator: fusing {len(order)} judge order with "
                        f"{len(window_score)} located-window scores\n"
                    )
                ordered = locator_mod.fuse_judged(ordered, window_score)
            rerank = Rerank(
                order=tuple(ordered),
                scores={
                    order[slot]: scores[slot] for slot in range(len(order))
                },
                mode=MODE_RERANK,
                # The ARTIFACT identity, as the oracle emits it
                # (`judge.name()` is the model_id): `hs-rerank-1:<hash>:<hash>`,
                # never the registry prefix. The short name stays in messages.
                judge=seat.model_id,
                judge_source=source,
                pairs=len(pairs),
            )
            timings = replace(
                timings,
                judge=judge_ms,
                # `daemon` is the socket round trip only; a one-shot child is
                # not a daemon (`judge.via_daemon()` is false in Rust for the
                # same reason), and its load is inside `judge`/`rerank` because
                # that is when the spawn happened.
                daemon=0 if opts.no_daemon else judge_ms,
                via_daemon=not opts.no_daemon,
                judge_pairs=len(pairs),
            )
    timings = replace(timings, rerank=_ms_since(t))

    outcome = assemble(
        chunks=chunks,
        static_hits=static_hits,
        bm25_hits=bm25_hits,
        plan=plan,
        fts_q=fts_q,
        k=opts.k,
        est_chunks=census.est_chunks,
        per_file=opts.per_file,
        rerank=rerank,
        skips=Skips(
            binary=stats.binary,
            too_big=stats.too_big,
            non_utf8=stats.non_utf8,
            failed=stats.failed,
        ),
        timings=replace(timings, total=_ms_since(started)),
        locator=None if opts.locator == "off" else opts.locator,
    )
    return to_json(outcome, query=opts.query, k=opts.k, detail=opts.detail)


__all__ = ["JudgeSeat", "RunOptions", "run"]
