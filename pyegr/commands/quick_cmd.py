"""``egr quick``: the never-indexed search verb, its knob resolution and the
``--embedder`` scope rules.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). The knobs are resolved here
rather than in :mod:`pyegr.quick_run` because the environment fallbacks and
their usage wording are argv policy; ``quick_run`` receives the resolved
``RunOptions``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TextIO

from .. import errors, quick_run
from ..errors import CommandError, EmptyQueryError, InvalidValueError, UsageError
from ..render import parse_detail, render_quick_human
from .shared import (
    DEFAULT_SLICE_WORDS,
    EMBEDDER_NAMES,
    _check_usize,
    _clamp_k,
    _resolve_locator,
    no_daemon_requested,
)


def _cmd_quick(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    _clamp_k(ns.k, err)
    no_daemon = no_daemon_requested(ns)

    if ns.budget <= 0.0:
        raise InvalidValueError(f"--budget must be > 0 (got {ns.budget:g})")
    if ns.max_bytes == 0:
        raise InvalidValueError("--max-bytes must be > 0 (got 0)")
    _check_usize("--max-bytes", ns.max_bytes)
    _check_usize("--per-file", ns.per_file)
    parse_detail(ns.detail)

    slice_words, depth, quota, union_cap = _resolve_quick_knobs(ns)
    judge, judge_explicit = _resolve_judge(ns.judge)
    locator = _resolve_locator(ns.locator)
    if no_daemon and judge == "embedder" and not ns.fast:
        # The one-shot child is a SCORER: it answers `Score` and nothing else,
        # so the cosine judge has no transport without a socket. Refused at the
        # argv boundary, before a tree is walked for a run that cannot finish.
        raise UsageError(
            "--no-daemon cannot serve --judge embedder: the one-shot child "
            "(`egr-gpu --oneshot`) answers Score only, and this front end has no "
            "in-process embedder",
            hint="start a daemon (`egr serve --detach`), or drop --judge embedder",
        )
    _embedder_scope(
        explicit=getattr(ns, "embedder", None),
        judge=judge,
        judge_explicit=judge_explicit,
        fast=bool(ns.fast),
        quiet=quiet,
        err=err,
    )

    # Constraint 9, and the oracle's order: an empty query is refused before
    # the tree is touched (`quick::run` bails above `canonical`).
    if ns.query.strip() == "":
        raise EmptyQueryError("quick failed: empty query — provide search terms")
    target = Path(ns.path)
    if not target.exists():
        raise CommandError(
            f"path not accessible: {target} — check the path exists and is readable"
        )

    opts = quick_run.RunOptions(
        query=ns.query,
        target=target,
        k=ns.k,
        detail=ns.detail,
        per_file=ns.per_file,
        fast=bool(ns.fast),
        slice_words=slice_words,
        static_depth=depth,
        bm25_quota=quota,
        union_cap=union_cap,
        judge=judge,
        judge_explicit=judge_explicit,
        locator=locator,
        no_ignore=bool(ns.no_ignore),
        budget_seconds=ns.budget,
        max_bytes=ns.max_bytes,
        embedder=getattr(ns, "embedder", None),
        quiet=quiet,
        no_daemon=no_daemon,
        infer_runtime=getattr(ns, "infer_runtime", None),
    )
    document = quick_run.run(opts, err=err)
    if json_mode:
        out.write(errors.encode_json(document) + "\n")
    else:
        out.write(render_quick_human(document, ns.detail))
    return 0


def _resolve_quick_knobs(
    ns: argparse.Namespace,
) -> tuple[int, int | None, int | None, int | None]:
    """Validate the four ranking knobs with the oracle's messages.

    Returns ``(slice_words, static_depth, bm25_quota, union_cap)``; ``None``
    means ``auto`` (route by query shape). The union cap is consumed twice —
    by the pass-1 census projection and by ``quick_run``'s plan.
    """
    raw_slice = ns.rerank_slice_words
    if raw_slice is None:
        env = os.environ.get("EGR_RERANK_SLICE_WORDS")
        if env is None:
            raw_slice = DEFAULT_SLICE_WORDS
        else:
            try:
                raw_slice = int(env.strip())
            except ValueError as exc:
                raise InvalidValueError(
                    "EGR_RERANK_SLICE_WORDS must be a non-negative integer "
                    f"(got '{env}'); 0 means use the whole chunk"
                ) from exc
    if raw_slice < 0:
        raise InvalidValueError(
            f"--rerank-slice-words must be >= 0 (got {raw_slice}); 0 means use the "
            "whole chunk (no slicing), a positive value keeps the first N words"
        )

    union = ns.union_cap
    if union is None:
        env = os.environ.get("EGR_UNION_CAP")
        if env is not None:
            try:
                union = int(env.strip())
            except ValueError as exc:
                raise InvalidValueError(f"EGR_UNION_CAP must be an integer (got '{env}')") from exc
    if union is not None:
        _check_usize("--union-cap", union)
        if not 1 <= union <= 200:
            raise InvalidValueError(
                f"--union-cap must be 1..=200 (got {union}); below 1 the candidate set "
                "is empty (nothing can be reranked), above 200 the union grows without "
                "the rerank's 28-slot design budget"
            )

    depth = _parse_auto_usize(
        "--static-depth", ns.static_depth, "EGR_STATIC_DEPTH", allow_zero=False
    )
    quota = _parse_auto_usize(
        "--bm25-quota", ns.bm25_quota, "EGR_BM25_QUOTA", allow_zero=True
    )
    return raw_slice, depth, quota, union


def _parse_auto_usize(
    flag: str, flag_val: str | None, env_key: str, *, allow_zero: bool
) -> int | None:
    raw = flag_val if flag_val is not None else os.environ.get(env_key)
    if raw is None:
        return None
    text = raw.strip()
    if text.lower() == "auto":
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise InvalidValueError(f"{flag} must be an integer or `auto` (got '{text}')") from exc
    if value < 0:
        raise InvalidValueError(f"{flag} must be an integer or `auto` (got '{text}')")
    if value == 0 and not allow_zero:
        raise InvalidValueError(
            f"{flag} must be >= 1 or `auto` (got 0); `auto` selects the query-shape default"
        )
    return value


def _resolve_judge(flag: str | None) -> tuple[str, bool]:
    if flag is not None:
        if flag not in ("hs1", "embedder"):
            raise InvalidValueError(f"--judge must be hs1 or embedder (got '{flag}')")
        return flag, True
    env = os.environ.get("EGR_JUDGE")
    explicit = env is not None
    value = (env or "hs1").strip().lower()
    if value not in ("hs1", "embedder"):
        raise InvalidValueError(f"--judge must be hs1 or embedder (got '{env}')")
    return value, explicit


def _embedder_scope(
    *,
    explicit: str | None,
    judge: str,
    judge_explicit: bool,
    fast: bool,
    quiet: bool,
    err: TextIO,
) -> None:
    """What ``--embedder`` means to ``quick`` (port of ``embedder_scope``).

    ``quick`` has no index embedder: stage 1 is the fixed potion filter and
    stage 2 is the judge, which reads the configured embedder only under
    ``--judge embedder``. An explicit flag with any other judge is a usage
    error naming the flag that would do what the caller meant; a *persisted*
    ``EGR_EMBEDDER`` is legitimate for ``search``/``index``, so it gets one
    stderr note instead of breaking every ``quick`` call.
    """
    if judge == "embedder" or fast or (not judge_explicit and _stage_two_may_fall_back()):
        return
    if explicit is not None:
        raise UsageError(
            f"--embedder {explicit} has no effect on `quick`: stage 1 is the fixed "
            f"potion static filter and stage 2 is the {judge} judge, so --embedder "
            "only selects the model for --judge embedder",
            hint="pass --judge embedder to rank with that embedder, or drop --embedder",
        )
    backend = os.environ.get("EGR_EMBEDDER")
    if backend is None or backend not in EMBEDDER_NAMES:
        return
    if not quiet:
        err.write(
            f"note: quick does not use the configured embedder '{backend}' (from "
            f"EGR_EMBEDDER): stage 1 is the fixed potion static filter and stage 2 is "
            f"the {judge} judge, so --embedder/EGR_EMBEDDER selects a model only for "
            "--judge embedder\n"
        )


def _stage_two_may_fall_back() -> bool:
    """Whether the default hs1 judge may fall back to the embedder.

    The Rust check inspects whether hs1's artifacts are staged on this box.
    The Python front end has no artifact registry yet, so it answers ``False``
    (no fallback): a missing-artifact box will need this updated with the judge
    lane. Rejecting an explicit flag is the safe direction — it never silently
    discards the ask.
    """
    return False
