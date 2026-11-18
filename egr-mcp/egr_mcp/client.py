"""Thin, testable subprocess wrapper around the ``egr`` hybrid-search CLI.

All process plumbing for the MCP server lives in this module so it can be
exercised directly (pytest, REPL) without any MCP machinery.

Key design points (matching how ``egr`` actually behaves, verified against
egr 0.5.0):

* ``egr`` is invoked with ``--quiet --json`` on every data call: stdout is
  pure JSON, and stderr stays quiet save for warnings. ``EGR_QUIET=1`` is
  additionally exported in the child environment as belt-and-braces.
* stderr is diagnostic, never the success signal. Only a nonzero exit is a
  failure, and then the tail of stderr (last ~2000 chars) is included in the
  error so callers can act on it.
* Every invocation has a timeout. On timeout the child is killed and
  :class:`EgrTimeoutError` (naming the command and the elapsed limit) is
  raised. Nothing is ever retried; a retried ``index`` would double work.
  For ``index`` specifically, a killed run leaves *committed* work behind —
  the run is incremental, so the same command resumes; the error says so.
* ``egr search`` with a missing/empty index exits 1 with a structured
  ``{"error":{"message","hint"}}`` whose hint says ``run 'egr index <path>'
  first``; that arrives here as :class:`EgrCommandError` with the hint
  attached.
* One quirk is normalised rather than passed through: a ``search`` that
  applies an unknown/inapplicable ``--path`` filter (and no other match)
  prints the literal text ``no results`` on stdout (not JSON) and exits 0.
  :meth:`EgrClient.run_egr` turns that into ``{"no_results": true}`` so
  downstream code never sees non-JSON. Any other non-JSON stdout on exit 0
  raises :class:`EgrJsonError` with the first 500 chars of stdout and stderr.
* Search responses are shaped by **explicit key selection**: known keys are
  taken, unknown keys are dropped, so additive changes in the binary never
  leak surprise fields into an agent's context. Renames and removals in the
  binary are breaking and bump :data:`MIN_EGR_VERSION`; additions are not.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

#: Absolute fallback path to the pre-built binary (used when EGR_BIN is unset
#: and no ``egr`` is on PATH). Points into the repository the binary ships
#: from; read-only for this package.
_DEFAULT_BIN = Path(
    "/media/ray/data/maintainance/basic-RE/egr/target/release/egr"
)

#: Lowest ``egr`` version this wrapper's search-result shaping is correct
#: for. A binary **rename or removal** of a key this wrapper selects bumps
#: the floor; a purely additive key does not (explicit key selection simply
#: ignores it). Checked once at startup; enforced per call.
MIN_EGR_VERSION = "0.5.0"

#: Hard cap on ``body`` text length (characters) for ``detail="full"``.
BODY_CHAR_LIMIT = 2000

#: Default timeout (seconds) for interactive-scale commands (search/status/drop).
DEFAULT_TIMEOUT_SECONDS = 120.0

#: Default timeout (seconds) for ``index``; indexing a large tree can take
#: minutes (~8 min per 4 MB measured). Overridable via ``EGR_MCP_INDEX_TIMEOUT``.
DEFAULT_INDEX_TIMEOUT_SECONDS = 1800.0


class EgrError(Exception):
    """Base class for every error raised by this package."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EgrBinaryMissingError(EgrError):
    """No usable ``egr`` binary could be resolved."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EgrVersionError(EgrError):
    """The resolved ``egr`` binary is older than :data:`MIN_EGR_VERSION`.

    Raised per call (never hard-exit: a startup message never reaches an
    agent's transcript, but an error on the first tool call does). The
    message names the found version, the required floor, and the fix.
    """

    def __init__(self, found: str, floor: str = MIN_EGR_VERSION) -> None:
        self.found = found
        self.floor = floor
        super().__init__(
            f"egr binary too old: found {found!r}, this egr-mcp release "
            f"requires >= {floor}. Fix: install egr >= {floor} (e.g. rebuild "
            "the egr binary and point EGR_BIN at it), then retry."
        )
        self.message = str(self)
class EgrTimeoutError(EgrError):
    """``egr`` did not finish within the allotted time and was killed."""

    def __init__(self, command: list[str], timeout: float) -> None:
        self.command = command
        self.timeout = timeout
        rendered = " ".join(command) if command else "<empty argv>"
        super().__init__(
            f"egr command timed out after {rendered_seconds(timeout)}s and was "
            f"killed (no retry attempted); for `index` the state may be "
            f"partial — the same command resumes incrementally: {rendered!r}"
        )
        self.message = str(self)


class EgrCommandError(EgrError):
    """``egr`` exited nonzero; ``stderr_tail`` carries its diagnostics.

    Since egr 0.4.0 the binary also emits a structured
    ``{"error": {"message", "hint"}}`` envelope on stdout when invoked with
    ``--json``. When present it is preferred (it carries the actionable
    ``hint``), and ``stderr_tail`` is kept as supporting detail.
    """

    def __init__(
        self,
        command: list[str],
        returncode: int,
        stderr_tail: str,
        message: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.command = command
        self.returncode = returncode
        self.stderr_tail = stderr_tail
        self.egr_message = message
        self.hint = hint
        rendered = " ".join(command) if command else "<empty argv>"
        if message:
            # Structured error: lead with what went wrong and what to do.
            msg = f"egr error (exit {returncode}): {message}"
            if hint:
                msg = f"{msg}\nfix: {hint}"
            if stderr_tail:
                msg = f"{msg}\negr stderr (tail):\n{stderr_tail}"
        else:
            msg = f"egr failed with exit code {returncode}: {rendered!r}"
            if stderr_tail:
                msg = f"{msg}\negr stderr (tail):\n{stderr_tail}"
        super().__init__(msg)
        self.message = str(self)


class EgrJsonError(EgrError):
    """``egr`` exited 0 but stdout was not parseable JSON."""

    def __init__(
        self, command: list[str], stdout_head: str, stderr_tail: str
    ) -> None:
        self.command = command
        self.stdout_head = stdout_head
        self.stderr_tail = stderr_tail
        msg = (
            "egr exited 0 but printed non-JSON output for command "
            f"{rendered_head(command)!r}"
        )
        msg += f"\nstdout (first 500 chars):\n{stdout_head}"
        if stderr_tail:
            msg += f"\negr stderr (tail):\n{stderr_tail}"
        super().__init__(msg)
        self.message = str(self)


class EgrUsageError(EgrError):
    """The tool call itself was invalid (bad argument combination)."""


def rendered_head(command: list[str]) -> str:
    """Return a short, shell-quoted rendering of ``command`` for messages."""
    import shlex

    return " ".join(shlex.quote(str(part)) for part in command)


def rendered_seconds(seconds: float) -> str:
    """Render a timeout for humans/agents: 1800, 60, 0.000001 (never 1e-06)."""
    text = f"{seconds:.6f}".rstrip("0").rstrip(".")
    return text if text else "0"


def resolve_binary(explicit: str | None = None) -> Path:
    """Resolve the egr binary path.

    Order of precedence: an explicit value (tests), else ``$EGR_BIN``, else
    ``shutil.which("egr")``, else the built-in absolute fallback path.

    :raises EgrBinaryMissingError: if nothing resolves to an existing file.
    :returns: absolute :class:`~pathlib.Path` to the binary.
    """
    if explicit:
        candidate = Path(explicit).expanduser()
        if not candidate.is_file():
            raise EgrBinaryMissingError(
                f"EGR_BIN points to a non-existent file: {candidate}"
            )
        return candidate.resolve()
    env = os.environ.get("EGR_BIN")
    if env:
        candidate = Path(env).expanduser()
        if not candidate.is_file():
            raise EgrBinaryMissingError(
                f"EGR_BIN points to a non-existent file: {candidate}"
            )
        return candidate.resolve()
    which = shutil.which("egr")
    if which:
        return Path(which).resolve()
    if _DEFAULT_BIN.is_file():
        return _DEFAULT_BIN
    raise EgrBinaryMissingError(
        "egr binary not found: set EGR_BIN to the egr executable "
        f"(no 'egr' on PATH and default location {_DEFAULT_BIN} does not exist)"
    )


def parse_egr_version(text: str) -> tuple[int, ...] | None:
    """Parse ``egr 0.5.0`` (or a bare ``0.5.0``) into a comparable tuple.

    Returns ``None`` when no version number can be extracted — an unparseable
    version is treated as a skew signal by :func:`check_version` only when it
    is a genuine failure; here it is simply reported.
    """
    text = text.strip()
    # Tolerate "egr 0.5.0", "0.5.0", "egr 0.5.0-abc123", "egr 0.5.0 (rev)".
    for token in text.replace("(", " ").replace(")", " ").split():
        parts = token.lstrip("v").split(".")
        if not parts or not parts[0].isdigit():
            continue
        components: list[int] = []
        ok = True
        for part in parts:
            head = ""
            for ch in part:
                if ch.isdigit():
                    head += ch
                else:
                    break
            if not head:
                ok = False
                continue
            components.append(int(head))
        if ok and components:
            return tuple(components)
    return None


def probe_version(binary: Path, timeout: float = 30.0) -> str:
    """Run ``<binary> --version`` and return the stripped stdout text."""
    command = [str(binary), "--version"]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise EgrTimeoutError(command=command, timeout=timeout) from None
    if proc.returncode != 0:
        raise EgrCommandError(
            command=command,
            returncode=proc.returncode,
            stderr_tail=tail(proc.stderr),
        )
    return proc.stdout.strip()


#: Version verdicts, frozen once per resolved binary path:
#: ``{binary_path: (version_text, problem_or_None)}``. Keyed by path so a
#: different ``EGR_BIN`` (tests, an upgraded install) re-probes instead of
#: inheriting another binary's verdict. This is the module's one sanctioned
#: piece of startup state, alongside the resolved default root.
_VERSION_VERDICTS: dict[str, tuple[str, str | None]] = {}


def ensure_version_ok() -> str:
    """Probe ``egr --version`` once per binary; enforce :data:`MIN_EGR_VERSION`.

    Returns the version text (e.g. ``egr 0.5.0``). Below the floor: prints a
    one-line ERROR to stderr naming both versions and the fix (a startup
    message never reaches an agent's transcript — the per-call
    :class:`EgrVersionError` raised here is what actually informs it), then
    raises that error on this and every subsequent call through the same
    binary. Above the floor, additive binary keys are absorbed by the
    explicit-key shaping, so no wrapper release is needed for additions.

    A probe failure (missing/timeout/nonzero-exit binary) is NOT cached:
    the underlying error propagates untouched.
    """
    binary = resolve_binary()
    key = str(binary)
    cached = _VERSION_VERDICTS.get(key)
    if cached is None:
        version = probe_version(binary)
        problem = check_version(version)
        _VERSION_VERDICTS[key] = (version, problem)
        if problem:
            print(f"egr-mcp ERROR: {problem}", file=sys.stderr)
    version, problem = _VERSION_VERDICTS[key]
    if problem:
        raise EgrVersionError(found=version)
    return version


def check_version(version_text: str, floor: str = MIN_EGR_VERSION) -> str | None:
    """Return a per-call error string when ``version_text`` is below ``floor``.

    ``None`` means the version is at/above the floor (or could not be
    parsed, in which case we stay quiet rather than block a possibly-fine
    binary — the shaping is additive-tolerant anyway).
    """
    parsed = parse_egr_version(version_text)
    if parsed is None:
        return None
    floor_parts = tuple(int(p) for p in floor.split("."))
    if parsed < floor_parts:
        return (
            f"egr binary too old: found '{version_text}', required floor "
            f"is {floor}. Fix: install egr >= {floor}, then retry."
        )
    return None


def clamp_k(k: int) -> int:
    """Clamp ``k`` into egr's accepted 1..=100 range, client-side.

    egr clamps ``--k`` itself, but we never want to send garbage: values
    outside 1..=100 are clamped here so callers can pass ``k=250`` without
    feeding the binary noise. Returns the clamped value.
    """
    try:
        value = int(k)
    except (TypeError, ValueError):
        return 10
    if value < 1:
        return 1
    if value > 100:
        return 100
    return value


class EgrClient:
    """Subprocess wrapper around one ``egr`` binary at a fixed root.

    Instances are immutable (no mutable attributes are ever written after
    ``__init__``); the MCP layer constructs one at startup and injects it
    into every tool call, and tests construct their own against a temp dir.
    """

    def __init__(
        self,
        root: str | Path | None = None,
    ) -> None:
        self.root = (
            str(Path(root).expanduser().resolve())
            if root is not None
            else str(Path.cwd().resolve())
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"EgrClient(root={self.root!r})"

    # ------------------------------------------------------------------
    # Core subprocess plumbing
    # ------------------------------------------------------------------

    def run_egr(
        self,
        args: list[str],
        root: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Run ``egr --quiet --json <args>`` and return parsed JSON.

        :param args: subcommand and its flags (never includes ``--root``;
            that is appended here only when a root is supplied).
        :param root: index root; ``None`` means "the server default" (this
            client's configured root, the server's process cwd).
        :param timeout: wall-clock seconds; raise on expiry, never retry.
        :raises EgrTimeoutError: on timeout (child killed).
        :raises EgrCommandError: on nonzero exit (stderr tail attached).
        :raises EgrJsonError: on exit 0 with unparseable stdout.
        :returns: the parsed JSON object dict.
        """
        if not isinstance(args, list) or not all(
            isinstance(a, str) for a in args
        ):
            raise EgrUsageError(
                "run_egr expects a list of str arguments, got "
                f"{args!r}"
            )
        # Version floor: probed once per binary, enforced on every data call
        # (a startup message never reaches an agent; this error does).
        ensure_version_ok()
        binary = resolve_binary()
        command = [str(binary), "--quiet", "--json"]
        effective_root = self.root if root is None else root
        if effective_root:
            command += ["--root", effective_root]
        command += args
        env = os.environ.copy()
        env["EGR_QUIET"] = "1"  # belt-and-braces alongside --quiet
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,  # never shell=True; argv list only
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # subprocess.run kills the child on expiry, then raises.
            raise EgrTimeoutError(command=command, timeout=timeout) from None
        except FileNotFoundError as exc:
            raise EgrBinaryMissingError(
                f"egr binary not found at {binary} ({exc}); "
                "set EGR_BIN to the egr executable"
            ) from exc
        stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        if rc != 0:
            # Since egr 0.4.0 a failing `--json` call also prints
            # {"error":{"message":…,"hint":…}} on STDOUT. Prefer that over
            # the stderr tail: it carries the actionable `hint`, and stderr
            # may be empty under --quiet. Falling back to stderr keeps older
            # binaries working.
            structured = self._structured_error(stdout)
            raise EgrCommandError(
                command=command,
                returncode=rc,
                stderr_tail=tail(stderr),
                message=structured[0] if structured else None,
                hint=structured[1] if structured else None,
            )
        text = stdout.strip()
        if text == "no results":
            # Verified quirk (egr 0.2.0, still present in 0.5.0): a
            # --path-filtered search with no hits prints this literal
            # string instead of JSON, exit 0.
            return {"no_results": True}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise EgrJsonError(
                command=command,
                stdout_head=stdout[:500],
                stderr_tail=tail(stderr),
            ) from exc
        if not isinstance(parsed, dict):
            raise EgrJsonError(
                command=command,
                stdout_head=stdout[:500],
                stderr_tail=tail(stderr),
            )
        return parsed

    # ------------------------------------------------------------------
    # Typed, nameable-arg facades over the four subcommands
    # ------------------------------------------------------------------

    @staticmethod
    def _structured_error(stdout: str) -> tuple[str, str] | None:
        """Extract (message, hint) from egr's JSON error envelope, if present."""
        text = stdout.strip()
        if not text.startswith("{"):
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        err = parsed.get("error") if isinstance(parsed, dict) else None
        if not isinstance(err, dict):
            return None
        message = str(err.get("message", "")).strip()
        hint = str(err.get("hint", "")).strip()
        if not message:
            return None
        return message, hint

    def search(
        self,
        query: str,
        path: str | None = None,
        k: int = 10,
        detail: str = "snippet",
        per_file: int = 3,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        root: str | None = None,
    ) -> dict[str, Any]:
        """Run ``egr search``; ``k`` clamped to 1..=100, ``detail`` validated.

        ``detail`` is one of ``paths`` | ``snippet`` | ``full`` (default
        ``snippet``); ``per_file`` is clamped to 0..=100 (0 disables the
        per-file cap). Results are shaped by explicit key selection; see
        :func:`shape_search_results`.
        """
        detail = validate_detail(detail)
        clamped_k = clamp_k(k)
        clamped_pf = clamp_per_file(per_file)
        args = ["search", query, "--k", str(clamped_k)]
        if path:
            args += ["--path", path]
        args += ["--detail", detail]
        if clamped_pf != 3:
            args += ["--per-file", str(clamped_pf)]
        raw = self.run_egr(args=args, root=root, timeout=timeout)
        return shape_search_results(raw, clamped_k, detail)

    def index(
        self,
        path: str,
        force: bool = False,
        no_ignore: bool = False,
        timeout: float | None = None,
        root: str | None = None,
    ) -> dict[str, Any]:
        """Run ``egr index <path>``.

        ``--root`` is passed only when the caller supplied one: since egr
        0.2.0 ``egr index /proj`` defaults its root to ``/proj`` itself, and
        inventing a root here would silently relocate the index.
        Timeout defaults to ``EGR_MCP_INDEX_TIMEOUT`` env or 1800 s.
        """
        if timeout is None:
            timeout = index_timeout_from_env()
        args = ["index", str(path)]
        if force:
            args += ["--force"]
        if no_ignore:
            args += ["--no-ignore"]
        raw = self.run_egr(args=args, root=root, timeout=timeout)
        return shape_index_summary(raw)

    def status(
        self,
        root: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Run ``egr status`` plus ``egr --version`` (``binary_version``).

        The version is served from the one-per-binary startup probe cache
        (see :func:`ensure_version_ok`) rather than spawning a second
        process per status call.
        """
        version = ensure_version_ok()
        raw = self.run_egr(args=["status"], root=root, timeout=timeout)
        return shape_status(raw, version)

    def drop(
        self,
        path: str | None = None,
        all: bool = False,
        root: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Run ``egr drop``; exactly one of ``path`` / ``all=True``."""
        if not path and not all:
            raise EgrUsageError(
                "drop requires exactly one of 'path' or 'all=true'; pass "
                "'all=true' explicitly to wipe the entire index"
            )
        if path and all:
            raise EgrUsageError(
                "drop received both 'path' and 'all=true'; pass exactly one "
                "(all=true is destructive and must be explicit and unambiguous)"
            )
        args = ["drop"]
        if all:
            args += ["--all"]
        elif path:
            args += [str(path)]
        raw = self.run_egr(args=args, root=root, timeout=timeout)
        return shape_drop(raw)

    def binary_version(self, timeout: float = 30.0) -> str:
        """Return ``egr --version`` output, stripped (e.g. ``egr 0.5.0``).

        Fresh probe each call (tests use this against swapped binaries);
        the data-call path uses the cached :func:`ensure_version_ok`.
        """
        return probe_version(resolve_binary(), timeout=timeout)

    # ------------------------------------------------------------------
    # Diagnostic / introspection helpers
    # ------------------------------------------------------------------

    def describe_startup(self) -> str:
        """One-line startup summary for the server's stderr log."""
        return (
            f"egr-mcp: binary={resolve_binary()} default_root={self.root} "
            f"index_timeout={rendered_seconds(index_timeout_from_env())}s"
        )


def tail(text: str, limit: int = 2000) -> str:
    """Return the last ``limit`` characters of ``text`` (diagnostic tail)."""
    if len(text) <= limit:
        return text
    return text[-limit:]


def index_timeout_from_env(default: float = DEFAULT_INDEX_TIMEOUT_SECONDS) -> float:
    """Read ``EGR_MCP_INDEX_TIMEOUT`` (seconds); fall back to ``default``.

    Invalid values fall back to the default rather than exploding at startup;
    zero/negative values are treated as invalid.
    """
    raw = os.environ.get("EGR_MCP_INDEX_TIMEOUT")
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value <= 0:
        return default
    return value


# ----------------------------------------------------------------------
# Argument validation helpers (pure; unit-testable)
# ----------------------------------------------------------------------


def validate_detail(detail: str) -> str:
    """Validate the ``detail`` level; returns it unchanged when valid.

    :raises EgrUsageError: for anything other than paths/snippet/full.
    """
    if detail not in ("paths", "snippet", "full"):
        raise EgrUsageError(
            f"invalid detail={detail!r}: must be one of "
            "'paths' | 'snippet' | 'full' "
            "(~1 KB / ~2 KB / ~19 KB per k=10 search respectively)"
        )
    return detail


def clamp_per_file(per_file: int) -> int:
    """Clamp ``per_file`` into 0..=100 (0 disables the cap)."""
    try:
        value = int(per_file)
    except (TypeError, ValueError):
        return 3
    if value < 0:
        return 0
    if value > 100:
        return 100
    return value


# ----------------------------------------------------------------------
# Response shaping (pure functions; unit-testable without the real binary)
# ----------------------------------------------------------------------


def shape_search_results(
    raw: dict[str, Any], k: int, detail: str = "snippet"
) -> dict[str, Any]:
    """Normalise a raw ``egr search`` payload for the MCP tool.

    Explicit key selection: take known keys, ignore unknown ones, so
    additive binary changes never leak surprise fields. ``rrf`` is dropped
    entirely (see README): its magnitude is meaningless and anti-correlated
    with relevance — only its ordering carries information, and that is
    already carried by ``rank`` and the array order.

    Kept per hit: ``rank``, ``path``, ``line``, ``line_end``, ``stale``,
    ``indexed_mtime``, ``legs``, ``cosine``, ``bm25``; ``match`` when detail is
    snippet/full; ``body`` + ``truncated`` when detail is full.
    Kept top level: ``query``, ``k``, ``files``, ``suppressed_same_file``, ``results``.

    ``stale``/``indexed_mtime`` are additive (egr 0.9.0) and are passed through
    unchanged rather than defaulted: a missing value on an older binary must
    read as *unknown to this wrapper*, not as ``"fresh"`` — inventing freshness
    is exactly the lie the field exists to prevent.
    """
    if raw.get("no_results"):
        return {
            "query": raw.get("query"),
            "k": k,
            "results": [],
            "note": (
                "egr reported 'no results'. Likely cause: the --path filter "
                "matched no accessible files under this root; drop the "
                "filter or check the path. If the index itself is empty, "
                "run the index tool first."
            ),
        }
    results: list[dict[str, Any]] = []
    for hit in raw.get("results", []):
        item: dict[str, Any] = {
            "rank": hit.get("rank"),
            "path": hit.get("path"),
            "line": hit.get("line"),
            "line_end": hit.get("line_end"),
            # Citation freshness, verbatim from the binary. Both keys are
            # additive and always present in egr >= 0.9.0; ``hit.get`` keeps
            # them ``None`` on an older binary rather than fabricating a
            # verdict. See CLI.md ``egr search`` for the four ``stale`` values.
            "stale": hit.get("stale"),
            "indexed_mtime": hit.get("indexed_mtime"),
            "legs": hit.get("legs"),
            "cosine": hit.get("cosine"),
            "bm25": hit.get("bm25"),
        }
        if detail in ("snippet", "full"):
            # egr emits `match` OR `body` per hit (CLI.md: match?|body?);
            # both are detail-gated keys, so select either when present.
            match = hit.get("match")
            if isinstance(match, dict):
                item["match"] = {
                    "line": match.get("line"),
                    "text": match.get("text"),
                    "synthetic": match.get("synthetic"),
                    # Verbatim source line, additive in egr 0.9.0: this is the
                    # field an agent can quote without reading the file.
                    # ``text`` above is a rendering (re-centred window,
                    # newlines flattened, ellipses added). ``quote`` is null
                    # for a preview, where no honest line exists.
                    "quote": match.get("quote"),
                    "quote_truncated": match.get("quote_truncated"),
                    # Three-state locator, additive in egr 0.9.0. "term" means
                    # the lexical leg backed this line; "occurrence" means a
                    # query token is really there but is not why the hit
                    # ranked; "preview" means no token occurs at all.
                    # ``synthetic`` is derived from this by the binary, so the
                    # two can never disagree — pass both through.
                    "locator": match.get("locator"),
                }
        if detail == "full":
            body = hit.get("body")
            if isinstance(body, str):
                if len(body) > BODY_CHAR_LIMIT:
                    item["body"] = body[:BODY_CHAR_LIMIT]
                    item["truncated"] = True
                else:
                    item["body"] = body
                    item["truncated"] = False
        results.append(item)
    return {
        "query": raw.get("query"),
        "k": raw.get("k", k),
        "files": raw.get("files"),
        "suppressed_same_file": raw.get("suppressed_same_file"),
        "results": results,
    }


def shape_index_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Pass through the ``egr index`` summary (already the documented
    shape). Exists so the MCP layer and tests share one canonical mapping."""
    return dict(raw)


def shape_status(raw: dict[str, Any], binary_version: str) -> dict[str, Any]:
    """Augment ``egr status`` output with the queried binary version."""
    shaped = dict(raw)
    shaped["binary_version"] = binary_version
    return shaped


def shape_drop(raw: dict[str, Any]) -> dict[str, Any]:
    """Pass through ``egr drop`` output (already the documented shape)."""
    return dict(raw)
