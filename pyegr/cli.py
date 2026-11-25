"""The ``egr`` argument surface and the command dispatch that can run today.

The contract is ``CLI.md``. This module owns argv parsing, exit-code taxonomy
and the JSON envelopes; the retrieval pipelines themselves belong to other
migration lanes, so commands that need them fail with a named
:class:`~pyegr.errors.UnsupportedError` rather than half-working. ``status``,
``status --fleet``, ``status --check``, ``verify`` and the ``drop``/``index``
argument checks are implemented here because they need no model.

Exit codes (CLI.md "Error contract"): ``0`` success, ``1`` command failure,
``2`` usage. A usage failure is a rejected flag *name* or *value*: one class,
one code, so an agent branching on 2 always retries with different argv.
"""

from __future__ import annotations

import argparse
import os
import socket as _socket
import time
import sqlite3
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Never, Sequence, TextIO, cast

import numpy as np
import numpy.typing as npt

from . import ceremony, drop as drop_mod, errors, freshness, quick_run, walk
from .ceremony import Kind
from .daemon import Daemon
from .errors import (
    CitationFormatError,
    CommandError,
    DropIntentError,
    EmptyQueryError,
    InvalidValueError,
    MissingSubcommandError,
    NotIndexedError,
    UnsupportedError,
    UsageError,
)
from .identity import IdentityError, known_model_id
from .render import parse_detail, render_quick_human, render_search_human
from .search import (
    SearchError,
    SearchIndex,
    SearchResult,
    SearchTimings,
    to_json,
)
from .store import Store, StoreError
from .stub_embedder import query_vector

#: The repo checkout this package lives in. Artifact paths are relative to it, the
#: same way the Rust registry's `default_dir` is.
REPO_ROOT = Path(__file__).resolve().parents[1]


def default_embedder() -> str:
    """`EGR_EMBEDDER` or the shipped default, matching the Rust resolution order
    for the one case this module needs: naming the identity in `--dry-run`."""
    return os.environ.get("EGR_EMBEDDER") or "f2llm"

VERSION = "egr 0.9.1"

EMBEDDER_NAMES = ("f2llm", "gemma", "stub")
DEFAULT_SLICE_WORDS = 110
DEFAULT_CHUNK_MAX_CHARS = 2000
MAX_TOKEN_CEILING = 262_144

_TOKEN_CEILING = {
    "f2llm": 40_960,
    "gemma": 262_144,
    "stub": 262_144,
    "auto": 262_144,
}


# ---------------------------------------------------------------------------
# parser: one global option set, usable before OR after the subcommand
# ---------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    """Argparse without its two habits that break the JSON contract.

    ``error()`` would print a plain-text usage block to stderr and raise
    ``SystemExit(2)``; with ``--json`` the caller must get one object on
    stdout instead, so every parse failure becomes a :class:`UsageError` at
    the single top-level renderer. ``--help``/``--version`` keep argparse's
    normal exit-0 behaviour.
    """

    def error(self, message: str) -> Never:
        raise UsageError(message)


def _add_global(parser: argparse.ArgumentParser) -> None:
    """Global flags. ``SUPPRESS`` defaults let a value before and a value after
    the subcommand coexist without the subparser resetting the earlier one."""
    parser.add_argument("--root", metavar="PATH", default=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--embedder", metavar="NAME", default=argparse.SUPPRESS)
    parser.add_argument("--infer-runtime", metavar="RT", default=argparse.SUPPRESS)
    parser.add_argument("--threads", metavar="N", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--attention-units", metavar="UNITS", type=int, default=argparse.SUPPRESS
    )
    parser.add_argument("--max-tokens", metavar="N", type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        "--allow-truncation", action="store_true", default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--chunk-overlap-lines", metavar="N", type=int, default=argparse.SUPPRESS
    )
    parser.add_argument("--no-daemon", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument(
        "--check-burn",
        metavar="MODE",
        choices=[
            "vs-ort",
            "vs-ref",
            "gemma-vs-ort",
            "gemma-vs-port",
            "gemma-bench",
        ],
        default=argparse.SUPPRESS,
    )


def build_parser() -> argparse.ArgumentParser:
    """The whole argv surface: six verbs plus the global options."""
    glob = _Parser(add_help=False)
    _add_global(glob)

    parser = _Parser(
        prog="egr",
        description="embedding grep: hybrid BM25+vector semantic search",
        parents=[glob],
    )
    parser.add_argument("--version", action="version", version=VERSION)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def verb(name: str, help_text: str, aliases: Sequence[str] = ()) -> argparse.ArgumentParser:
        return sub.add_parser(
            name,
            aliases=list(aliases),
            help=help_text,
            parents=[glob],
        )

    index = verb("index", "Index a file or folder (incremental).")
    index.add_argument("path", metavar="PATH")
    index.add_argument("--force", action="store_true")
    index.add_argument("--no-ignore", action="store_true")
    index.add_argument("--dry-run", action="store_true")
    index.add_argument("--chunk-max-chars", metavar="CHARS", type=int)
    index.add_argument("--doc-title", metavar="MODE")

    search = verb("search", "Hybrid search: BM25 + vector, fused.")
    search.add_argument("query", metavar="QUERY")
    search.add_argument("--path")
    search.add_argument("--k", type=int, default=10)
    search.add_argument("--detail", default="paths", metavar="LEVEL")
    search.add_argument("--show", action="store_true")
    search.add_argument("--per-file", type=int, default=3, metavar="N")
    search.add_argument("--vector-weight", type=float, metavar="W")
    search.add_argument("--lexical-weight", type=float, metavar="W")
    search.add_argument("--query-task", metavar="TASK")

    quick = verb("quick", "One-shot semantic search over a never-indexed tree.")
    quick.add_argument("query", metavar="QUERY")
    quick.add_argument("path", metavar="PATH")
    quick.add_argument("--k", type=int, default=10)
    quick.add_argument("--detail", default="paths", metavar="LEVEL")
    quick.add_argument("--per-file", type=int, default=1, metavar="N")
    quick.add_argument("--fast", action="store_true")
    quick.add_argument("--budget", type=float, default=10.0, metavar="SECONDS")
    quick.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024, metavar="BYTES")
    quick.add_argument("--no-ignore", action="store_true")
    quick.add_argument("--rerank-slice-words", type=int, metavar="N")
    quick.add_argument("--union-cap", type=int, metavar="N")
    quick.add_argument("--static-depth", metavar="N|auto")
    quick.add_argument("--bm25-quota", metavar="N|auto")
    quick.add_argument("--judge", metavar="NAME")
    quick.add_argument("--locator", metavar="MODE")

    status = verb("status", "Index status: paths, chunks, model, consistency.")
    status.add_argument("--fleet", action="store_true")
    status.add_argument("--check", action="store_true")

    drop = verb("drop", "Remove a path (or everything with --all).")
    drop.add_argument("path", nargs="?", metavar="PATH")
    drop.add_argument("--all", action="store_true")

    verify = verb("verify", "Verify a quoted citation against live bytes.")
    verify.add_argument("path_line", metavar="PATH:LINE")
    verify.add_argument("--quote", required=True)

    return parser


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse, validate, dispatch. Returns the exit code; never raises.

    ``stdout``/``stderr`` are injectable so the contract tests can assert the
    exact bytes without a subprocess. ``--json`` is detected from raw argv
    before parsing, exactly like the oracle, so even a rejected flag *name*
    comes back as one JSON object.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    json_mode = "--json" in args
    quiet = "--quiet" in args

    try:
        parser = build_parser()
        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:  # --help / --version
            return int(exc.code or 0)

        command = ns.command
        if command is None:
            if getattr(ns, "check_burn", None) is not None:
                raise UnsupportedError(
                    "--check-burn needs the Rust inference lane; this front end has no runtime",
                    hint="run the oracle binary for the numerics gate",
                )
            raise MissingSubcommandError("a subcommand is required")

        root = _resolve_root(getattr(ns, "root", None))
        _validate_globals(ns)
        return _dispatch(command, ns, root, json_mode=json_mode, quiet=quiet, out=out, err=err)
    except errors.EgrError as exc:
        return errors.render_failure(exc, json_mode=json_mode, stdout=out, stderr=err)
    except KeyboardInterrupt:
        err.write("interrupted\n")
        return 130
    except BrokenPipeError:
        return 0
    except Exception as exc:  # backstop: never a traceback-shaped failure
        internal = CommandError(
            f"internal error: {exc}",
            hint="re-run with the same arguments; if it repeats, this is an egr bug",
        )
        return errors.render_failure(internal, json_mode=json_mode, stdout=out, stderr=err)


def _resolve_root(raw: Any) -> Path:
    """Canonicalize the root once, at the boundary.

    Every path comparison downstream is form-sensitive (the Rust tree learned
    this with the ``--root .`` anomaly), and the oracle resolves the root
    before dispatch even for commands that do not use it.
    """
    display = "(cwd)" if raw is None else str(raw)
    base = Path.cwd() if raw is None else Path(str(raw))
    try:
        return base.resolve(strict=True)
    except OSError as exc:
        reason = exc.strerror or str(exc)
        suffix = f" (os error {exc.errno})" if exc.errno is not None else ""
        raise CommandError(
            f"--root not accessible: {display}: {reason}{suffix}",
            hint="check the path exists and is readable",
        ) from exc


# ---------------------------------------------------------------------------
# validation: flag values are usage errors, and the wording is the oracle's
# ---------------------------------------------------------------------------


def _validate_globals(ns: argparse.Namespace) -> None:
    embedder = getattr(ns, "embedder", None)
    if embedder is not None and embedder not in EMBEDDER_NAMES:
        raise InvalidValueError(
            "--embedder must be one of: "
            f"{', '.join(EMBEDDER_NAMES)} (got '{embedder}')"
        )

    runtime = getattr(ns, "infer_runtime", None)
    if runtime is not None and runtime not in ("ort", "burn"):
        raise InvalidValueError(f"--infer-runtime must be ort or burn (got '{runtime}')")

    threads = getattr(ns, "threads", None)
    if threads is not None and (threads == 0 or threads > 32):
        raise InvalidValueError(f"--threads must be 1..=32 (got {threads})")

    units = getattr(ns, "attention_units", None)
    if units is not None and units < 10_000:
        raise InvalidValueError(
            f"--attention-units must be >= 10000 (got {units}); smaller than one "
            "short chunk and the batcher would loop forever"
        )

    max_tokens = getattr(ns, "max_tokens", None)
    if max_tokens is not None:
        backend = embedder or os.environ.get("EGR_EMBEDDER") or "auto"
        if backend not in EMBEDDER_NAMES:
            backend = "auto"
        ceiling = _TOKEN_CEILING[backend]
        if max_tokens == 0 or max_tokens > ceiling:
            raise InvalidValueError(
                f"--max-tokens must be 1..={ceiling} for backend '{backend}' (got "
                f"{max_tokens}) — the ceiling is that model's max_position_embeddings, "
                "and attention cost grows with the SQUARE of sequence length"
            )

    overlap = getattr(ns, "chunk_overlap_lines", None)
    if overlap is not None and overlap > 20:
        raise InvalidValueError(f"--chunk-overlap-lines must be 0..=20 (got {overlap})")


def _dispatch(
    command: str,
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    match command:
        case "index":
            return _cmd_index(ns, root, json_mode=json_mode, out=out, err=err)
        case "search":
            return _cmd_search(ns, root, json_mode=json_mode, out=out, err=err)
        case "quick":
            return _cmd_quick(
                ns, root, json_mode=json_mode, quiet=quiet, out=out, err=err
            )
        case "status":
            return _cmd_status(
                ns, root, json_mode=json_mode, quiet=quiet, out=out, err=err
            )
        case "drop":
            return _cmd_drop(ns, root, json_mode=json_mode, out=out, err=err)
        case "verify":
            return _cmd_verify(ns, root, json_mode=json_mode, quiet=quiet, out=out, err=err)
        case _:
            raise UsageError(f"unknown command '{command}'")


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------


def _cmd_index(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    force = bool(ns.force)
    dry_run = bool(ns.dry_run)
    # CLI.md: --force exists to wipe an index and a dry run writes nothing, so
    # the pair has no meaning to guess. Usage (exit 2), not a command failure.
    if force and dry_run:
        raise UsageError("--force has nothing to wipe under --dry-run (drop one of them)")

    chunk_max = ns.chunk_max_chars
    clamped = None
    if chunk_max is not None:
        clamped = min(20_000, max(500, chunk_max))
        if clamped != chunk_max:
            err.write(f"warning: --chunk-max-chars clamped to {clamped}\n")
    doc_title = ns.doc_title
    if doc_title is not None and doc_title not in ("none", "file", "parent"):
        raise InvalidValueError(
            f"--doc-title must be none, file or parent (got '{doc_title}')"
        )

    target = walk.canonical(Path(ns.path))
    # `--root` absent means the index lives beside the target: the target
    # itself for a directory, its PARENT for a named file (`<file>/egr` cannot
    # exist). Same rule as `Cmd::Index` in the oracle's main.rs.
    if getattr(ns, "root", None) is not None:
        index_root = root
    else:
        index_root = target if target.is_dir() else target.parent

    # The chunker, the ceremony digest and the embedder all read these from the
    # environment; the oracle's Config::apply has written the resolved value
    # before dispatch. Setting them in ONE place keeps the dry run and the real
    # run on one value, and makes `--doc-title none` actually re-key the index
    # (the digest reads EGR_DOC_TITLE, not argv).
    if clamped is not None:
        os.environ["EGR_CHUNK_MAX_CHARS"] = str(clamped)
    if doc_title is not None:
        os.environ["EGR_DOC_TITLE"] = {
            "none": "",
            "file": "file",
            "parent": "parent",
        }[doc_title]
    if getattr(ns, "allow_truncation", False):
        os.environ["EGR_ALLOW_TRUNCATION"] = "1"
    max_tokens = getattr(ns, "max_tokens", None)
    if max_tokens is not None:
        os.environ["EGR_MAX_TOKENS"] = str(max_tokens)

    if not dry_run:
        # Local import: this pulls numpy and the ETL path, which a dry run and
        # every other read verb must not pay for at start-up.
        from . import index as index_cmd

        return index_cmd.run(
            target=target,
            root=index_root,
            force=force,
            no_ignore=bool(ns.no_ignore),
            backend=getattr(ns, "embedder", None) or default_embedder(),
            runtime=getattr(ns, "infer_runtime", None),
            no_daemon=bool(getattr(ns, "no_daemon", False)),
            repo_root=REPO_ROOT,
            json_mode=json_mode,
            quiet=bool(getattr(ns, "quiet", False)),
            out=out,
            err=err,
        )

    backend = getattr(ns, "embedder", None) or default_embedder()
    model = known_model_id(backend, REPO_ROOT)

    # The real run refuses a chunk cap the model cannot attend to; a dry run that
    # predicted a cap the run would refuse is the same class of lie as a read
    # creating state. Same check, same message, same exit.
    #
    # The MESSAGE is byte-identical to the binary; the HINT is not. The oracle's
    # hint here is a suffix of its own message ("note that attention cost grows
    # …"), because its `default_hint` falls through to the else arm and something
    # upstream re-splits the text. Ours names the three real remedies, which is
    # what the field is for.
    from . import index_embed

    index_embed.preflight(backend, chunk_max or 2000, via_daemon=False)
    started = time.perf_counter()
    plan = walk.dry_run(index_root, target, no_ignore=bool(ns.no_ignore))
    walk_ms = int((time.perf_counter() - started) * 1000)
    total_ms = int((time.perf_counter() - started) * 1000)

    obj = plan.as_json_obj()
    # The oracle's key ORDER with `model` and `timings_ms` folded in; byte parity
    # is the contract, so insertion order is load-bearing here.
    ordered: dict[str, object] = {
        "dry_run": True,
        "wrote": False,
        "root": obj["root"],
        "target": obj["target"],
        "model": model,
        "files_seen": obj["files_seen"],
        "files_would_update": obj["files_would_update"],
        "files_unchanged": obj["files_unchanged"],
        "chunks": obj["chunks"],
        "bytes": obj["bytes"],
        "cached_vectors": obj["cached_vectors"],
        "est_seconds": obj["est_seconds"],
        "skipped": obj["skipped"],
        "timings_ms": {"walk": walk_ms, "total": total_ms},
    }
    if json_mode:
        # The shared encoder: compact separators and no ASCII escaping, which is
        # what makes the oracle's bytes reproducible for non-ASCII paths.
        out.write(errors.encode_json(ordered) + "\n")
    else:
        err.write(
            f"would index {ordered['files_would_update']} files / "
            f"{ordered['chunks']} chunks ({ordered['bytes']} bytes) "
            f"in ~{ordered['est_seconds']}s; wrote nothing\n"
        )
    return 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


def _reject_no_daemon(ns: argparse.Namespace) -> None:
    """`--no-daemon` cannot be honoured by this front end, so it must not be ignored.

    The port has no in-process model: every embed goes to a daemon. Accepting the
    flag and quietly using one anyway is the `--embedder` defect in a new coat —
    a documented knob that does nothing. `index` already refuses it in
    `index_embed.open_embedder`; `search` and `quick` reach the same refusal here.
    """
    if not getattr(ns, "no_daemon", False):
        return
    raise UsageError(
        "--no-daemon needs an in-process model, which this front end does not have",
        hint="drop --no-daemon (a daemon must serve the model), or run the Rust binary",
    )


def _cmd_search(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    _reject_no_daemon(ns)
    started = time.perf_counter()
    k = _clamp_k(ns.k, err)
    detail = parse_detail(ns.detail)
    if bool(ns.show):
        err.write(
            "warning: --show is deprecated; use --detail full "
            "(snippet adds a 160-char match line per hit)\n"
        )
        detail = "full"
    _check_usize("--per-file", ns.per_file)

    vector_weight = _search_weight(
        "--vector-weight", "EGR_VECTOR_WEIGHT", getattr(ns, "vector_weight", None), err
    )
    lexical_weight = _search_weight(
        "--lexical-weight", "EGR_LEXICAL_WEIGHT", getattr(ns, "lexical_weight", None), err
    )

    # The oracle checks the query before the index: an empty query is a caller
    # bug, not "no results", and it must never reach the store.
    if ns.query.strip() == "":
        raise EmptyQueryError("empty query — provide search terms")
    if vector_weight <= 0.0 and lexical_weight <= 0.0:
        raise CommandError("--vector-weight and --lexical-weight are both 0 — nothing can match")
    if not (root / "egr" / "index.db").is_file():
        raise NotIndexedError(f"not indexed: {root} — run `egr index <path>` first")

    t_store = time.perf_counter()
    model_id, dim, db_count, index_task = _open_index_meta(root)
    store_open_ms = _ms_since(t_store)

    runtime = _search_runtime(ns)
    _check_model_gate(model_id, dim, ns)
    query_task = ns.query_task or os.environ.get("EGR_QUERY_TASK") or "code retrieval"
    if index_task is not None and index_task != query_task:
        # Not an error (mixed use is legitimate), but silent recall loss is not
        # (SPEC §7.3): the index was embedded under a different query task.
        err.write(
            f"warning: query task {query_task!r} differs from the index's recorded "
            f"{index_task!r} — the index was embedded under that task; mixed use is "
            "allowed but may change recall\n"
        )

    qvec: npt.NDArray[np.float32] | None = None
    query_embed_ms = 0
    via_daemon = False
    if vector_weight > 0.0:
        t_query = time.perf_counter()
        qvec, via_daemon = _query_vector(
            ns, model_id=model_id, dim=dim, runtime=runtime, query_task=query_task, err=err
        )
        query_embed_ms = _ms_since(t_query)

    # T6/S8: `--path` resolves against `--root` and canonicalizes; a vanished
    # scope is an empty result set with a warning, never an error. Resolved
    # AFTER the query embed because the oracle measures it there (its early
    # return still carries `query_embed`), and both legs then see the scope.
    scope: str | None = None
    if ns.path is not None:
        scope = _canonical_scope(str(ns.path), root)
        if scope is None:
            err.write(f"warning: --path {ns.path} not accessible — returning no results\n")
            _emit_search(
                to_json(
                    SearchResult(
                        query=ns.query,
                        k=k,
                        files=0,
                        suppressed_same_file=0,
                        timings=SearchTimings(
                            store_open=store_open_ms,
                            query_embed=query_embed_ms,
                            via_daemon=via_daemon,
                            total=_ms_since(started),
                        ),
                    )
                ),
                detail,
                json_mode=json_mode,
                out=out,
            )
            return 0

    try:
        with SearchIndex.open_root(root) as index:
            result = index.search(
                ns.query,
                qvec,
                k=k,
                per_file=ns.per_file,
                vec_weight=vector_weight,
                lex_weight=lexical_weight,
                detail=detail,
                scope=scope,
            )
            # The CLI-owned half of the stage split: everything the search core
            # cannot see. `total` is taken before rendering, exactly like the
            # oracle's (emit time is not in it).
            result = replace(
                result,
                timings=replace(
                    result.timings,
                    store_open=store_open_ms,
                    query_embed=query_embed_ms,
                    via_daemon=via_daemon,
                    total=_ms_since(started),
                ),
            )
            document = _search_document(result, index)
    except (SearchError, StoreError, sqlite3.Error) as exc:
        raise CommandError(str(exc)) from exc

    _emit_search(document, detail, json_mode=json_mode, out=out)
    return 0


def _ms_since(start: float) -> int:
    """Truncating milliseconds, as `Instant::elapsed().as_millis()`."""
    return int((time.perf_counter() - start) * 1000)


def _canonical_scope(raw: str, root: Path) -> str | None:
    """`--path` as a canonical absolute path, or None when it is inaccessible.

    A relative scope resolves against `--root`, not the cwd (T6). The oracle
    canonicalizes, so a path that does not exist is a warning plus an empty
    result set (S8), never an error. The scope is NOT required to be under the
    root: an existing outside path canonicalizes and then matches no chunk, so
    the answer is `results: []` at exit 0 — same shape as any empty fusion.
    """
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        return str(candidate.resolve(strict=True))
    except OSError:
        return None


def _emit_search(
    document: dict[str, Any], detail: str, *, json_mode: bool, out: TextIO
) -> None:
    """One emission point for both the normal and the vanished-scope return."""
    if json_mode:
        out.write(errors.encode_json(document) + "\n")
    else:
        out.write(render_search_human(document, detail))


def _search_weight(
    flag: str, env_key: str, flag_value: float | None, err: TextIO
) -> float:
    """One fusion weight: flag, then env, then 1.0; clamped 0..=4.

    The flag path is the config layer's (already validated); the env path is
    hand-edited, so an unparseable value warns and keeps the default rather
    than failing the search (``src/commands/search.rs::weight``).
    """
    if flag_value is not None:
        raw: float = flag_value
    else:
        text = os.environ.get(env_key)
        if text is None:
            return 1.0
        try:
            raw = float(text)
        except ValueError:
            err.write(f"warning: {env_key}={text!r} is not a number — using default 1\n")
            return 1.0
    clamped = min(4.0, max(0.0, raw))
    if clamped != raw:
        err.write(f"warning: {flag} clamped {raw} -> {clamped}\n")
    return clamped


def _search_runtime(ns: argparse.Namespace) -> str:
    """The embedder's runtime name, as the Rust client resolves it.

    ``RuntimeKind::resolved()`` for the EMBEDDER seat is ``ort`` unless
    ``EGR_INFER_RUNTIME`` says otherwise (an index's vectors are not
    runtime-keyed, so that flip needs its own measurement). Residency is keyed
    ``(model_id, runtime)``, so the request has to name it.
    """
    explicit = getattr(ns, "infer_runtime", None) or os.environ.get("EGR_INFER_RUNTIME")
    return str(explicit) if explicit else "ort"


def _open_index_meta(root: Path) -> tuple[str, int, int, str | None]:
    """``(model_id, dim, chunk_count, query_task)`` from the index meta.

    ``Store.open_existing`` is the read path (constraint 7): it never creates
    ``<root>/egr/``, and the model/dim gate is applied here instead of through
    ``Store.open`` so the message can name the flag that disagreed.
    """
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"open index {root / 'egr' / 'index.db'}: {exc}") from exc
    if store is None:
        raise NotIndexedError(f"not indexed: {root} — run `egr index <path>` first")
    with store:
        try:
            model_id, dim_text = store.stored_backend()
            count = store.count()
            task = store.get_meta("query_task")
            meta = store.vec_meta()
        except (StoreError, sqlite3.Error) as exc:
            raise CommandError(f"read index {root}: {exc}") from exc
    if count == 0:
        raise CommandError("index empty — run `egr index <path>` first")
    if meta.count != count:
        raise CommandError(
            f"index inconsistent: DB has {count} chunks, vector file has {meta.count} "
            "— rerun `egr index`"
        )
    try:
        dim = int(dim_text)
    except ValueError as exc:
        raise CommandError(
            f"index meta dim {dim_text!r} is not a number (corrupt index?)"
        ) from exc
    return model_id, dim, count, task


def _check_model_gate(model_id: str, dim: int, ns: argparse.Namespace) -> None:
    """Refuse to search an index with a different model family than asked for.

    The index's own ``model_id`` is the hashed artifact identity (weights +
    tokenizer, SPEC §2.5) and Python cannot recompute it, so the request always
    carries the id the index recorded. What can still disagree is the *family*
    the caller named, and then the honest answer is the oracle's swap gate.
    """
    requested = getattr(ns, "embedder", None) or os.environ.get("EGR_EMBEDDER")
    if requested is None or requested == "auto" or model_id.startswith(requested):
        return
    raise CommandError(
        f"index built with model '{model_id}' dim {dim}; refusing to mix with "
        f"--embedder {requested}. Run `egr index --force` against the same root to "
        "rebuild.",
        hint="re-run `egr index --force` to rebuild with the current model",
    )


def _query_vector(
    ns: argparse.Namespace,
    *,
    model_id: str,
    dim: int,
    runtime: str,
    query_task: str,
    err: TextIO,
) -> tuple[npt.NDArray[np.float32], bool]:
    """Embed the query for the index's model, through the daemon when needed.

    Returns `(vector, via_daemon)`. `via_daemon` is the `timings_ms` key: the
    oracle reports whether a socket served the embed, and for the stub it is
    always False here because the stub needs no daemon — its query ceremony is
    identity, so `pyegr.stub_embedder` is the same function the indexer used
    (already parity-gated by the committed search golden). A real model's query
    text is ceremony-decorated CLIENT side — the daemon must see exactly the
    string the §9.1 cache key was built from.
    """
    kind = Kind.from_model_id(model_id)
    if kind is Kind.Stub:
        return query_vector(ns.query), False
    text = ceremony.query(kind, query_task, ns.query)
    daemon = Daemon.default()
    ping = daemon.ping()
    if not ping.can_serve(model_id, runtime):
        held = ", ".join(ping.servable_labels()) or "nothing"
        raise CommandError(
            f"socket {daemon.socket_path} cannot serve model '{model_id}' on {runtime}; "
            f"it holds: {held}",
            hint="start a daemon that can load that model (`egr serve`), or search "
            "the Rust oracle instead",
        )
    reply = daemon.embed((text,), kind="query", model_id=model_id, runtime=runtime)
    if reply.dim != dim:
        raise CommandError(
            f"daemon answered dim {reply.dim}, expected {dim} for '{model_id}' — "
            "the daemon's model does not match the index",
            hint="check `egr status` and restart the daemon with the index's model",
        )
    if reply.truncated:
        if not getattr(ns, "allow_truncation", False):
            raise CommandError(
                "the query was cut by the daemon's token cap — it would search for a "
                "different string than you typed (§9.8)",
                hint="pass --allow-truncation to accept the cut, or shorten the query",
            )
        err.write(f"warning: daemon truncated the query ({reply.truncated} text)\n")
    return np.asarray(reply.vectors[0], dtype=np.float32), True


def _search_document(result: SearchResult, index: SearchIndex) -> dict[str, Any]:
    """The oracle's hit objects, in the oracle's key order, plus freshness.

    ``pyegr.search.to_json`` is the ported writer; it deliberately omits
    ``stale``/``indexed_mtime`` and this command needs them, because
    ``render_search_human`` refuses a hit that cannot prove its citation is
    still there. One ``stat`` per emitted row, compared in whole seconds
    (``src/freshness.rs``). ``match`` and ``body`` are copied through where the
    detail level produced them, in the position the oracle emits them.
    """
    document = cast(dict[str, Any], to_json(result))
    hits = cast(list[Any], document["results"])
    index_ids = [hit.chunk_id for hit in result.results]
    facts: dict[int, tuple[int, int]] = {}
    if index_ids:
        placeholders = ",".join("?" * len(index_ids))
        rows = index.conn.execute(
            f"SELECT id, mtime, size FROM chunks WHERE id IN ({placeholders})", index_ids
        ).fetchall()
        facts = {int(row[0]): (int(row[1]), int(row[2])) for row in rows}
    rebuilt: list[dict[str, Any]] = []
    for hit, raw in zip(result.results, hits):
        indexed_mtime, indexed_size = facts.get(hit.chunk_id, (0, 0))
        stale = _freshness(hit.path, indexed_mtime, indexed_size)
        entry: dict[str, Any] = {
            "rank": raw["rank"],
            "path": raw["path"],
            "line": raw["line"],
            "line_end": raw["line_end"],
            "stale": stale,
            "indexed_mtime": indexed_mtime,
            "legs": raw["legs"],
            "cosine": raw["cosine"],
            "bm25": raw["bm25"],
            "rrf": raw["rrf"],
        }
        if "match" in raw:
            entry["match"] = raw["match"]
        if "body" in raw:
            entry["body"] = raw["body"]
        rebuilt.append(entry)
    document["results"] = rebuilt
    return document


def _freshness(path: str, indexed_mtime: int, indexed_size: int) -> str:
    """One citation's verdict: fresh / changed / deleted / unknown.

    mtime is compared in whole seconds because the index stores unix seconds;
    full precision would call every file written inside one second `changed`.
    A stat that fails for anything but absence is `unknown`, never `fresh`
    (SPEC §2.6: no claim the facts cannot back).
    """
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "deleted"
    except OSError:
        return "unknown"
    if int(info.st_mtime) == indexed_mtime and info.st_size == indexed_size:
        return "fresh"
    return "changed"


# ---------------------------------------------------------------------------
# quick
# ---------------------------------------------------------------------------


def _cmd_quick(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    _reject_no_daemon(ns)
    _clamp_k(ns.k, err)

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


def _resolve_locator(flag: str | None) -> str:
    raw = flag if flag is not None else os.environ.get("EGR_LOCATOR")
    if raw is None:
        return "off"
    value = raw.strip().lower()
    if value in ("", "off"):
        return "off"
    if value in ("pick", "maxsim-rrf"):
        return value
    raise InvalidValueError(
        f"--locator must be one of: off (default), pick, maxsim-rrf (got '{value}')"
    )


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


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _cmd_status(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    if bool(ns.fleet):
        return _status_fleet(json_mode=json_mode, out=out, err=err)
    return _status_root(
        root, check=bool(ns.check), json_mode=json_mode, quiet=quiet, out=out, err=err
    )


def _status_root(
    root: Path,
    *,
    check: bool,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    daemon = _daemon_status(_socket_path_from_env(), err=err)
    # `Store.open_existing` is the store lane's read path: it returns None
    # without creating `<root>/egr/` (constraint 7) and owns the schema/meta
    # knowledge, so this command does not re-implement either.
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"open index {root / 'egr' / 'index.db'}: {exc}") from exc
    if store is None:
        document: dict[str, Any] = {
            "root": str(root),
            "indexed": False,
            "daemon": daemon,
        }
        if json_mode:
            out.write(errors.encode_json(document) + "\n")
            return 0
        out.write(f"root: {root}\n")
        out.write("not indexed — run `egr index <path>`\n")
        _print_daemon_human(daemon, out)
        return 0

    with store:
        try:
            model, dim_text = store.stored_backend()
            total = store.count()
            paths = _paths_with_counts(store.db)
            verdict, mismatch = _vectors_verdict(store, dim_text, total)
            stale = _staleness(store.db, err=err) if check else None
        except (StoreError, sqlite3.Error) as exc:
            raise CommandError(f"read index {root}: {exc}") from exc

    if json_mode:
        document = {
            "root": str(root),
            "indexed": True,
            "model": model,
            "dim": _as_int(dim_text),
            "chunks": total,
            "paths": len(paths),
            "vectors": verdict,
            "vectors_mismatch": mismatch,
            "daemon": daemon,
        }
        if stale is not None:
            document["stale"] = stale
        out.write(errors.encode_json(document) + "\n")
        return 0

    out.write(f"root: {root}\n")
    out.write(f"model: {model} (dim {dim_text})\n")
    out.write(f"chunks: {total} across {len(paths)} paths\n")
    if verdict == "missing":
        out.write("vectors: MISSING — rerun `egr index`\n")
    else:
        meta = store.vec_meta()
        if verdict == "consistent":
            out.write(f"vectors: {meta.count} rows x dim {meta.dim} (int8) — consistent\n")
        else:
            out.write(
                f"vectors: {meta.count} rows x dim {meta.dim} — INCONSISTENT with DB "
                f"({total} chunks, model dim {dim_text}): "
                f"{mismatch or 'unknown mismatch'}; rerun `egr index`\n"
            )
    for path, count in paths[:40]:
        out.write(f"  {count:>5}  {path}\n")
    if len(paths) > 40:
        out.write(f"  ... and {len(paths) - 40} more paths\n")
    if stale is not None:
        out.write(
            "stale: {} files — {} fresh, {} changed, {} deleted, {} unknown\n".format(
                stale["files"],
                stale["fresh"],
                stale["changed"],
                stale["deleted"],
                stale["unknown"],
            )
        )
        for row in stale["paths"]:
            out.write(f"  {row['status']:>8}  {row['path']}\n")
    _print_daemon_human(daemon, out)
    return 0


def _status_fleet(*, json_mode: bool, out: TextIO, err: TextIO) -> int:
    sockets = _fleet_sockets()
    entries: list[dict[str, Any] | None] = []
    failures: list[tuple[Path, BaseException]] = []
    for socket_path in sockets:
        info, failure = _probe_daemon(socket_path)
        if info is not None:
            entries.append(_fleet_object(info, socket_path))
        else:
            entries.append(None)
            if failure is not None:
                failures.append((socket_path, failure))

    if json_mode:
        out.write(errors.encode_json({"fleet": entries}) + "\n")
        for socket_path, failure in failures:
            err.write(f"fleet: {socket_path} not answering ({failure}) — left alone\n")
        return 0

    running = [(path, info) for path, info in zip(sockets, entries) if info is not None]
    for socket_path, info in running:
        assert info is not None
        residents = info.get("residents") or []
        out.write(
            f"daemon: {socket_path} (pid {info.get('pid')}, uptime "
            f"{info.get('uptime_s')}s, rss {info.get('rss_mb')} MB, "
            f"{info.get('requests_served')} requests, {len(residents)} resident)\n"
        )
    for socket_path in sockets:
        if socket_path not in [p for p, _ in running]:
            out.write(f"daemon: {socket_path} not answering (left alone)\n")
    if not sockets:
        out.write("no daemons running\n")
    return 0


# ---------------------------------------------------------------------------
# drop
# ---------------------------------------------------------------------------


def _cmd_drop(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    path = ns.path
    all_ = bool(ns.all)
    # Destructive intent must be unambiguous; both forms are a command
    # failure (exit 1) in the oracle, not the usage class, because the argv is
    # well formed and the ambiguity is semantic.
    if path is not None and all_:
        raise DropIntentError("drop takes either a path or --all, not both")
    if path is None and not all_:
        raise DropIntentError("specify a path or --all")
    try:
        result = drop_mod.drop(root, path=path, all=all_)
    except drop_mod.DropError as exc:
        # The drop layer speaks in its own error type; the CLI owns the envelope
        # vocabulary, so the translation happens here and nowhere else.
        message = str(exc)
        if message.startswith("not indexed:"):
            raise NotIndexedError(message) from exc
        raise CommandError(message) from exc
    if json_mode:
        out.write(errors.encode_json(result.as_json_obj()) + "\n")
    else:
        err.write(result.human() + "\n")
    return 0


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def _cmd_verify(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    path_line: str = ns.path_line
    quote: str = ns.quote
    # Dispatch-level check, exactly like the oracle: a citation that is not
    # PATH:LINE is a malformed invocation (exit 2), not a read error.
    if not _citation_is_well_formed(path_line):
        raise CitationFormatError(
            f"verify needs a PATH:LINE citation (got '{path_line}') — e.g. src/main.rs:42"
        )

    path_str, line_str = path_line.rsplit(":", 1)
    requested_line = int(line_str.strip())
    path = Path(path_str) if Path(path_str).is_absolute() else root / path_str

    try:
        raw = path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        verdict = _VerifyVerdict(
            found=False,
            byte_offset=None,
            line=None,
            crlf=False,
            stale="deleted",
        )
    except OSError as exc:
        # An unreadable file says nothing about the citation's truth, so it is a
        # command failure (exit 1), never `deleted`. Wording mirrors the oracle.
        reason = f"{exc.strerror} (os error {exc.errno})"
        raise CommandError(
            f"cannot read {path} — the citation cannot be checked: {reason}",
            hint=f"the citation cannot be checked: {reason}",
        ) from exc
    else:
        verdict = _verdict_in_bytes(raw, quote, requested_line)
        verdict = _VerifyVerdict(
            found=verdict.found,
            byte_offset=verdict.byte_offset,
            line=verdict.line,
            crlf=verdict.crlf,
            stale=_freshness_for_file(root, path),
        )

    if (
        verdict.line is None
        and not quiet
        and verdict.stale != "deleted"
        and path.exists()
    ):
        try:
            newlines = path.read_bytes().count(b"\n")
        except OSError:
            newlines = 0
        if requested_line > newlines:
            err.write(
                f"warning: {path}:{requested_line} is past EOF (file has {newlines} "
                "newlines) — quoting the file, not the line\n"
            )

    if json_mode:
        out.write(
            errors.encode_json(
                {
                    "found": verdict.found,
                    "byte_offset": verdict.byte_offset,
                    "line": verdict.line,
                    "crlf": verdict.crlf,
                    "stale": verdict.stale,
                }
            )
            + "\n"
        )
        return 0

    def human_opt(value: int | None) -> str:
        return "-" if value is None else str(value)

    out.write(f"found: {verdict.found}\n")
    out.write(f"byte_offset: {human_opt(verdict.byte_offset)}\n")
    out.write(f"line: {human_opt(verdict.line)}\n")
    out.write(f"crlf: {verdict.crlf}\n")
    out.write(f"stale: {verdict.stale}\n")
    return 0


@dataclass(frozen=True, slots=True)
class _VerifyVerdict:
    found: bool
    byte_offset: int | None
    line: int | None
    crlf: bool
    stale: str


def _verdict_in_bytes(raw: bytes, quote: str, requested_line: int) -> _VerifyVerdict:
    """Locate ``quote`` in ``raw`` bytes; port of ``verdict_in_bytes``."""
    crlf = b"\r\n" in raw
    newlines = raw.count(b"\n")
    if not raw:
        line_count = 0
    elif raw.endswith(b"\n"):
        line_count = newlines
    else:
        line_count = newlines + 1
    if requested_line > line_count:
        return _VerifyVerdict(False, None, None, crlf, "unknown")
    needle = quote.encode()
    offset = raw.find(needle) if needle else -1
    if offset < 0:
        return _VerifyVerdict(False, None, None, crlf, "unknown")
    line = raw[:offset].count(b"\n") + 1
    return _VerifyVerdict(True, offset, line, crlf, "unknown")


def _freshness_for_file(root: Path, path: Path) -> str:
    """Freshness against the index, or ``unknown`` when the root has none."""
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"read index {root}: {exc}") from exc
    if store is None:
        return "unknown"
    key = _canonical_or_self(path)
    with store:
        try:
            row = store.db.execute(
                "SELECT mtime, size FROM files WHERE path=?", (str(key),)
            ).fetchone()
        except sqlite3.Error as exc:
            raise CommandError(
                f"read the index's files table: {exc}",
                hint="the index database is unreadable; rerun `egr index`",
            ) from exc
    if row is None:
        return "unknown"
    return freshness.freshness_for(str(key), int(row[0]), int(row[1])).stale


# ---------------------------------------------------------------------------
# status helpers: SQLite inventory, EGR2 header, freshness, daemon probe
# ---------------------------------------------------------------------------


def _paths_with_counts(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    return [
        (str(path), int(count))
        for path, count in conn.execute(
            "SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path"
        )
    ]


def _vectors_verdict(
    store: Store, db_dim: str, total: int
) -> tuple[str, str | None]:
    """``consistent`` / ``inconsistent`` / ``missing``, plus the reason.

    Mirrors ``commands/status.rs::verdict``: row count AND dim are compared,
    because a stale-width vector file makes every cosine wrong even when the
    counts happen to agree.
    """
    try:
        meta = store.vec_meta()
    except StoreError:
        return "missing", None
    reasons: list[str] = []
    if meta.count != total:
        reasons.append(f"row count {meta.count} != {total} chunks")
    try:
        model_dim: int | None = int(db_dim.strip())
    except ValueError:
        model_dim = None
    if model_dim != meta.dim:
        reasons.append(f"vector dim {meta.dim} != model dim {db_dim}")
    if reasons:
        return "inconsistent", "; ".join(reasons)
    return "consistent", None


def _staleness(conn: sqlite3.Connection, *, err: TextIO) -> dict[str, Any]:
    try:
        rows = conn.execute("SELECT path, mtime, size FROM files ORDER BY path").fetchall()
    except sqlite3.Error as exc:
        raise CommandError(
            f"read the index's files table: {exc}",
            hint="the index database is unreadable; rerun `egr index`",
        ) from exc
    counts = {"fresh": 0, "changed": 0, "deleted": 0, "unknown": 0}
    nonfresh: list[dict[str, str]] = []
    for path, mtime, size in rows:
        verdict, _ = _verdict(str(path), int(mtime), int(size), err=err)
        counts[verdict] += 1
        if verdict != "fresh":
            nonfresh.append({"path": str(path), "status": verdict})
    return {
        "files": len(rows),
        "fresh": counts["fresh"],
        "changed": counts["changed"],
        "deleted": counts["deleted"],
        "unknown": counts["unknown"],
        "paths": nonfresh,
    }


def _verdict(
    path: str, indexed_mtime: int, indexed_size: int, *, err: TextIO | None = None
) -> tuple[str, int]:
    """Freshness for one stored path; ``unknown`` is a first-class answer.

    Thin tuple view over :mod:`pyegr.freshness`, kept because ``status`` counts
    verdicts by position. The one implementation lives there.
    """
    verdict = freshness.freshness_for(
        path, indexed_mtime, indexed_size, err=err
    )
    return verdict.stale, verdict.indexed_mtime


def _canonical_or_self(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except OSError:
        return path


# ---------------------------------------------------------------------------
# daemon socket: status/status --fleet use one read-only `stats` op
# ---------------------------------------------------------------------------


def _socket_path_from_env() -> Path:
    explicit = os.environ.get("EGR_SOCKET")
    if explicit:
        return Path(explicit)
    return _default_socket()


def _default_socket() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "egr" / "daemon.sock"
    return Path(f"/tmp/egr-{os.getuid()}") / "daemon.sock"


def _fleet_sockets() -> list[Path]:
    """Every daemon socket in the scan dirs, sorted and deduped.

    A daemon lives in whichever directory its parent resolved first; the fleet
    scan checks both so a `status --fleet` is not blind to half the box. The
    ``EGR_TEST_FLEET_DIRS`` override is the oracle's own test seam — parity
    tests (and the Rust suite) must be able to point the scan somewhere
    harmless.
    """
    override = os.environ.get("EGR_TEST_FLEET_DIRS")
    dirs: list[Path] = []
    if override is not None and override.strip():
        dirs.extend(Path(part) for part in override.split(":") if part)
    else:
        runtime = os.environ.get("XDG_RUNTIME_DIR")
        if runtime:
            dirs.append(Path(runtime) / "egr")
        dirs.append(Path(f"/tmp/egr-{os.getuid()}"))
    seen: list[Path] = []
    for directory in dirs:
        try:
            candidates = sorted(directory.glob("*.sock"))
        except OSError:
            continue
        for candidate in candidates:
            if candidate not in seen:
                seen.append(candidate)
    return seen


def _daemon_status(socket_path: Path, *, err: TextIO) -> dict[str, Any]:
    info, failure = _probe_daemon(socket_path)
    if info is None:
        if failure is not None:
            err.write(f"daemon: status probe failed ({failure})\n")
        return {
            "running": False,
            "pid": None,
            "uptime_s": None,
            "rss_mb": None,
            "socket": str(socket_path),
        }
    return {
        "running": True,
        "pid": info.get("pid"),
        "uptime_s": info.get("uptime_s"),
        "rss_mb": info.get("rss_mb"),
        "vram_mb": info.get("vram_mb"),
        "vram_peak_mb": info.get("vram_peak_mb"),
        "requests_served": info.get("requests_served"),
        "residents": info.get("residents", []),
        "socket": str(socket_path),
    }


def _fleet_object(info: dict[str, Any], socket_path: Path) -> dict[str, Any]:
    return {
        "running": True,
        "pid": info.get("pid"),
        "uptime_s": info.get("uptime_s"),
        "rss_mb": info.get("rss_mb"),
        "vram_mb": info.get("vram_mb"),
        "vram_peak_mb": info.get("vram_peak_mb"),
        "requests_served": info.get("requests_served"),
        "socket": str(socket_path),
        "residents": info.get("residents", []),
    }


def _probe_daemon(socket_path: Path) -> tuple[dict[str, Any] | None, BaseException | None]:
    """Send one ``stats`` request. ``(info, None)`` or ``(None, reason)``.

    Absence (EACCES included) is ``(None, None)`` — a node that cannot be
    reached is the normal ``running:false`` answer. Anything else is a
    malformed reply and the reason is reported.
    """
    payload = b'{"v":1,"op":"stats"}'
    try:
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as sock:
            sock.settimeout(2.0)
            sock.connect(str(socket_path))
            sock.sendall(struct.pack(">I", len(payload)) + payload)
            header = _read_exact(sock, 4)
            (length,) = struct.unpack(">I", header)
            if length == 0 or length > 64 * 1024 * 1024:
                return None, ValueError(f"declared frame length {length} out of range")
            body = _read_exact(sock, length)
    except (FileNotFoundError, ConnectionRefusedError, PermissionError, NotADirectoryError):
        return None, None
    except OSError as exc:
        return None, exc
    try:
        import json

        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return None, exc
    if not isinstance(decoded, dict) or "pid" not in decoded:
        return None, ValueError("stats reply is not an object with a pid")
    return decoded, None


def _read_exact(sock: _socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        piece = sock.recv(remaining)
        if not piece:
            raise ConnectionError("connection closed before the full frame")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _print_daemon_human(daemon: dict[str, Any], out: TextIO) -> None:
    if daemon.get("running"):
        out.write(
            f"daemon: running (pid {daemon.get('pid')}, uptime "
            f"{daemon.get('uptime_s')}s, rss {daemon.get('rss_mb')} MB, "
            f"{daemon.get('requests_served')} requests) at {daemon.get('socket')}\n"
        )
    else:
        out.write(f"daemon: not running (socket would be {daemon.get('socket')})\n")


# ---------------------------------------------------------------------------
# small shared guards
# ---------------------------------------------------------------------------


def _clamp_k(value: int, err: TextIO) -> int:
    _check_usize("--k", value)
    clamped = min(100, max(1, value))
    if clamped != value:
        err.write(f"warning: k clamped {value} -> {clamped}\n")
    return clamped


def _check_usize(flag: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidValueError(f"{flag} must be a non-negative integer (got {value})")


def _citation_is_well_formed(value: str) -> bool:
    """``PATH:LINE`` where LINE parses as ``usize``, like the oracle's dispatch.

    Rust's ``usize::from_str`` accepts a leading ``+`` and surrounding spaces
    and rejects ``-1`` and non-digits; the oracle turns all of those into the
    same exit-2 citation error, so this does too. ``str.isdigit`` alone would
    accept non-ASCII digits, hence the ``isascii`` guard.
    """
    head, sep, tail = value.rpartition(":")
    if not sep or not head:
        return False
    digits = tail.strip()
    if digits.startswith("+"):
        digits = digits[1:]
    if not (digits.isascii() and digits.isdigit()):
        return False
    # A line number past usize is a parse failure in the oracle's dispatch, so
    # it is the same usage error rather than a citation past EOF.
    return int(digits) <= 2**64 - 1


def _as_int(value: str) -> Any:
    try:
        return int(value.strip())
    except ValueError:
        return value


if __name__ == "__main__":
    raise SystemExit(main())
