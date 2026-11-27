"""The ``egr`` argument surface and the dispatch that routes to each verb.

The contract is ``CLI.md``. This module owns argv parsing, the exit-code
taxonomy and the dispatch table; the verb handlers live one per module under
:mod:`pyegr.commands` (split out 2026-11-26 at the seam the file's own sections
drew, after it reached 64,557 B against the 35,840 B cap). The one thing with no
implementation here is the numerics gate behind ``--check-burn``, which needs the
Rust inference lane and is refused by name.

Exit codes (CLI.md "Error contract"): ``0`` success, ``1`` command failure,
``2`` usage. A usage failure is a rejected flag *name* or *value*: one class,
one code, so an agent branching on 2 always retries with different argv.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Never, Sequence, TextIO

from . import errors
from .commands.drop_cmd import _cmd_drop
from .commands.index_cmd import _cmd_index
from .commands.quick_cmd import _cmd_quick
from .commands.search_cmd import _cmd_search
from .commands import serve_cmd
from .commands.shared import (
    EMBEDDER_NAMES,
    _resolve_locator,
)
from .commands.status_cmd import _cmd_status
from .commands.verify_cmd import _cmd_verify

# The CLI's error vocabulary. ``commands/`` raises these too; the names live here
# because this module owns the exit-code taxonomy, and the contract tests assert
# ``cli.EmptyQueryError``/``cli.UsageError``. ``_resolve_locator`` is re-exported
# for the same reason (test_quick_run imports it from here).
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
from .identity import IdentityError


VERSION = "egr 0.9.2"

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
        # `serve` and `--check-burn` belong to the inference lane. Dispatch them
        # BEFORE parsing so their flags reach `egr-gpu` untouched: a Python
        # parser that does not know `--idle` would reject the daemon's own flag.
        # Only when stdout/stderr were not injected, because a test harness that
        # captures output cannot survive an exec.
        if stdout is None and stderr is None and serve_cmd.wants_daemon(args):
            return serve_cmd.exec_gpu(args)

        parser = build_parser()
        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:  # --help / --version
            return int(exc.code or 0)

        command = ns.command
        if command is None:
            if getattr(ns, "check_burn", None) is not None:
                raise UnsupportedError(
                    "--check-burn was not dispatched to the inference lane",
                    hint="run `egr-gpu --check-burn`, which owns the numerics gate",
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


if __name__ == "__main__":
    raise SystemExit(main())
