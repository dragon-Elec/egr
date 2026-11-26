"""Thin, testable subprocess wrapper around the ``egr`` hybrid-search CLI.

All process plumbing for the MCP server lives in this module so it can be
exercised directly (pytest, REPL) without any MCP machinery. Response shaping
lives in :mod:`egr_mcp.shaping` so it can be tested with no binary at all.

Key design points (matching how ``egr`` actually behaves):

* ``egr`` is invoked with ``--quiet --json`` on every data call: stdout is
  pure JSON, and stderr stays quiet save for warnings. ``EGR_QUIET=1`` is
  additionally exported in the child environment as belt-and-braces.
* stderr is diagnostic, never the success signal. Only a nonzero exit is a
  failure, and then the structured ``{"error":{"message","hint"}}`` envelope
  is preferred over the stderr tail, because the hint is what an agent can act
  on.
* Every invocation has a timeout. On timeout the child is killed and
  :class:`EgrTimeoutError` (naming the command and the elapsed limit) is
  raised. Nothing is ever retried; a retried ``index`` would double work.
* The shim never computes. It selects keys, truncates for display, and passes
  citations through verbatim — see :mod:`egr_mcp.shaping`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .backend import (
    BACKEND_ENV,
    PYEGR,
    RUST,
    VERBS,
    VERB_PROBES,
    child_env,
    command_prefix,
    identity,
    probe_fleet,
    probe_quick_judge,
    probe_verb,
    resolve_backend as _resolve_backend,
)
from .shaping import (
    BODY_CHAR_LIMIT,
    shape_drop,
    shape_index_summary,
    shape_quick_results,
    shape_search_results,
    shape_status,
    shape_status_fleet,
)

__all__ = [
    "BODY_CHAR_LIMIT",
    "DEFAULT_QUICK_PER_FILE",
    "EgrBinaryMissingError",
    "EgrCapabilityError",
    "EgrClient",
    "EgrCommandError",
    "EgrError",
    "EgrJsonError",
    "EgrTimeoutError",
    "EgrUsageError",
    "EgrVersionError",
    "MIN_EGR_VERSION",
    "check_capabilities",
    "check_version",
    "clamp_k",
    "clamp_per_file",
    "ensure_version_ok",
    "index_timeout_from_env",
    "quick_timeout_from_env",
    "resolve_backend",
    "resolve_binary",
    "shape_quick_results",
    "shape_search_results",
    "shape_status_fleet",
    "tail",
    "validate_detail",
]

#: Fallback path to the pre-built binary, derived from THIS file so a checkout
#: works without configuration and no machine-specific absolute path is baked
#: in. Order of precedence is EGR_BIN, then PATH, then this — see
#: :func:`resolve_binary`. In an editable install (``pip install -e .``) the
#: package lives at ``<repo>/egr-mcp/egr_mcp/``, so this resolves to
#: ``<repo>/target/release/egr``.
_DEFAULT_BIN = Path(__file__).resolve().parents[2] / "target" / "release" / "egr"

#: Coarse version floor. A binary **rename or removal** of a key this wrapper
#: selects bumps the floor; a purely additive key does not (explicit key
#: selection simply ignores it).
#:
#: This floor is deliberately *not* raised to the version that introduced
#: ``quick``: ``egr --version`` still reports ``0.7.0`` for a codebase many
#: milestones newer, so a version number cannot distinguish a binary that has
#: ``quick`` from one that does not. :func:`check_capabilities` answers that
#: question by probing, which is the only honest test.
MIN_EGR_VERSION = "0.5.0"

#: Default timeout (seconds) for interactive-scale commands.
DEFAULT_TIMEOUT_SECONDS = 120.0

#: Default timeout (seconds) for ``index``; indexing a large tree can take
#: minutes (~8 min per 4 MB measured). Overridable via ``EGR_MCP_INDEX_TIMEOUT``.
DEFAULT_INDEX_TIMEOUT_SECONDS = 1800.0

#: Default timeout (seconds) for ``quick``. ``quick`` refuses on its own
#: ``--budget`` (default 10 s) *before* embedding, so this is only the outer
#: guard: a cold judge load plus a large tree can exceed the budget without
#: the binary noticing. Overridable via ``EGR_MCP_QUICK_TIMEOUT``.
DEFAULT_QUICK_TIMEOUT_SECONDS = 300.0

#: ``quick``'s own ``--per-file`` default (0 disables). It is 1, not
#: ``search``'s 3, because ``quick`` DROPS later chunks of a repeated path
#: instead of backfilling: a never-seen tree's top-k should be k distinct
#: answers, where ``search`` promises k rows from a known index. Pinned to the
#: CLI's default in ``CLI.md`` ("`--per-file N` (default 1, `0` disables)").
DEFAULT_QUICK_PER_FILE = 1


class EgrError(Exception):
    """Base class for every error raised by this package."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EgrBinaryMissingError(EgrError):
    """No usable ``egr`` binary could be resolved."""


class EgrVersionError(EgrError):
    """The resolved ``egr`` binary is older than :data:`MIN_EGR_VERSION`.

    Raised per call (never hard-exit: a startup message never reaches an
    agent's transcript, but an error on the first tool call does).
    """

    def __init__(self, found: str, floor: str = MIN_EGR_VERSION) -> None:
        self.found = found
        self.floor = floor
        super().__init__(
            f"egr binary too old: found {found!r}, this egr-mcp release "
            f"requires >= {floor}. Fix: install egr >= {floor} (e.g. rebuild "
            "the egr binary and point EGR_BIN at it), then retry."
        )


class EgrCapabilityError(EgrError):
    """The binary passes the version floor but lacks a capability we expose.

    This is the honest replacement for a version lie: ``egr --version`` says
    ``0.7.0`` for builds many milestones apart, so a 0.7.0 floor is satisfied
    by an installed binary that has no ``quick`` and no ``--judge``. The probe
    is what distinguishes them.
    """

    def __init__(self, missing: list[str], version: str) -> None:
        self.missing = missing
        self.version = version
        rendered = "; ".join(missing)
        super().__init__(
            f"egr binary {version!r} passes the version floor but is missing "
            f"required capability: {rendered}. The version string cannot tell "
            "these builds apart (it reads 0.7.0 across many milestones), so "
            "egr-mcp probes the binary instead. Fix: rebuild egr from the "
            "current tree (`cargo build --release`) and point EGR_BIN at that "
            "binary, or reinstall the packaged egr."
        )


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


class EgrCommandError(EgrError):
    """``egr`` exited nonzero; the structured envelope carries the hint.

    ``hint`` is kept as its own attribute so the MCP layer can surface it
    intact rather than burying it in a rendered string.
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


def resolve_backend(explicit: str | None = None) -> str:
    """Resolve the front end for one call; a bad ``EGR_MCP_BACKEND`` is an error."""
    try:
        return _resolve_backend(explicit)
    except ValueError as exc:
        raise EgrError(str(exc)) from exc


def backend_command(backend: str) -> list[str]:
    """The argv prefix: the binary, or this interpreter running the port."""
    return command_prefix(
        backend, str(resolve_binary()) if backend == RUST else ""
    )


def backend_key(backend: str) -> str:
    """Cache key for a probe verdict: binary path or interpreter."""
    return identity(
        backend, str(resolve_binary()) if backend == RUST else ""
    )


def parse_egr_version(text: str) -> tuple[int, ...] | None:
    """Parse ``egr 0.5.0`` (or a bare ``0.5.0``) into a comparable tuple."""
    text = text.strip()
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




def probe_version(
    prefix: list[str],
    timeout: float = 30.0,
    env: dict[str, str] | None = None,
) -> str:
    """Run ``<prefix> --version``; same failures as any other probed command."""
    command = [*prefix, "--version"]
    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            env=env,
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


def check_version(version_text: str, floor: str = MIN_EGR_VERSION) -> str | None:
    """Return an error string when ``version_text`` is below ``floor``.

    ``None`` means at/above the floor, or unparseable — an unparseable version
    stays quiet rather than blocking a possibly-fine binary, since
    :func:`check_capabilities` is the real gate.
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


# ----------------------------------------------------------------------
# Capability probing: the honest gate
# ----------------------------------------------------------------------

#: Probes run per backend identity: ``{key: [missing, ...]}``. A different
#: binary, interpreter or ``EGR_BIN`` re-probes instead of inheriting a verdict.
_CAPABILITY_VERDICTS: dict[str, list[str]] = {}
_VERSION_VERDICTS: dict[str, tuple[str, str | None]] = {}
#: Per-verb behaviour probe for the port: ``{(backend_key, verb): (served, detail)}``.
_PYEGR_VERDICTS: dict[tuple[str, str], tuple[bool, str]] = {}
def _verb_served(backend: str, verb: str) -> tuple[bool, str]:
    """Is ``verb`` served by ``backend``? The Rust binary serves every verb."""
    if backend == RUST or verb not in VERB_PROBES:
        return True, ""
    key = (backend_key(backend), verb)
    cached = _PYEGR_VERDICTS.get(key)
    if cached is None:
        try:
            cached = probe_verb(verb)
        except TimeoutError as exc:
            raise EgrTimeoutError(command=exc.args[0], timeout=exc.args[1]) from None
        _PYEGR_VERDICTS[key] = cached
    return cached


def ensure_verb_supported(backend: str, verb: str) -> None:
    """Raise one named error when this backend cannot run ``verb``."""
    served, detail = _verb_served(backend, verb)
    if served:
        return
    alternative = RUST if backend == PYEGR else PYEGR
    raise EgrError(
        f"`{verb}` is not available on the {backend} backend: {detail}\n"
        f"fix: run `{verb}` on the {alternative} backend "
        f"({BACKEND_ENV}={alternative})"
    )


def check_capabilities(version: str | None = None) -> list[str]:
    """Probe the resolved backend for the verbs this wrapper exposes.

    Returns human-readable gaps (empty means all present), cached per backend
    identity. Rust: ``quick --help`` (verb + ``--judge``) and ``status --fleet
    --json`` (fleet envelope). pyegr: one bounded behavioural probe per verb in
    :data:`VERBS`, because argv presence is not implementation.

    Why probe rather than compare versions: ``egr --version`` reports ``0.7.0``
    for a codebase ten milestones newer, and a genuinely old installed 0.7.0
    passes a 0.7.0 floor while lacking both ``quick`` and ``--judge``. A
    version comparison cannot answer "does this binary have the flag"; running
    the binary can.
    """
    backend = resolve_backend()
    key = backend_key(backend)
    cached = _CAPABILITY_VERDICTS.get(key)
    if cached is not None:
        return cached
    missing: list[str] = []
    try:
        if backend == RUST:
            binary = str(resolve_binary())
            for probe in (probe_quick_judge, probe_fleet):
                gap = probe(binary)
                if gap:
                    missing.append(gap)
        else:
            for verb in VERBS:
                served, detail = _verb_served(backend, verb)
                if not served:
                    missing.append(f"`{verb}`: {detail}")
    except TimeoutError as exc:
        raise EgrTimeoutError(command=exc.args[0], timeout=exc.args[1]) from None
    _CAPABILITY_VERDICTS[key] = missing
    return missing


def ensure_version_ok(explicit_backend: str | None = None) -> str:
    """Probe ``<backend> --version`` once; enforce the coarse floor.

    Returns the version text (e.g. ``egr 0.9.1``). Below the floor: prints a
    one-line ERROR to stderr and raises :class:`EgrVersionError` on this and
    every subsequent call through the same backend.

    A probe failure (missing/timeout/nonzero-exit binary) is NOT cached.
    """
    backend = resolve_backend(explicit_backend)
    key = backend_key(backend)
    cached = _VERSION_VERDICTS.get(key)
    if cached is None:
        version = probe_version(
            backend_command(backend),
            env=child_env(backend) if backend == PYEGR else None,
        )
        problem = check_version(version)
        _VERSION_VERDICTS[key] = (version, problem)
        if problem:
            print(f"egr-mcp ERROR: {problem}", file=sys.stderr)
    version, problem = _VERSION_VERDICTS[key]
    if problem:
        raise EgrVersionError(found=version)
    return version


def ensure_capabilities_ok() -> str:
    """Version floor first, then the capability probe. Returns the version."""
    backend = resolve_backend()
    version = ensure_version_ok(backend)
    missing = check_capabilities(version)
    if missing:
        if backend == RUST:
            raise EgrCapabilityError(missing=missing, version=version)
        raise EgrError(
            f"the {backend} backend ({version}) does not serve: "
            f"{'; '.join(missing)}\nfix: run those verbs on the rust backend "
            f"({BACKEND_ENV}=rust), or use a checkout with the lane merged"
        )
    return version


def clamp_k(k: int) -> int:
    """Clamp ``k`` into egr's accepted 1..=100 range, client-side."""
    try:
        value = int(k)
    except (TypeError, ValueError):
        return 10
    if value < 1:
        return 1
    if value > 100:
        return 100
    return value


def clamp_per_file(per_file: int, default: int = 3) -> int:
    """Clamp ``per_file`` into 0..=100 (0 disables the cap).

    ``default`` is what a non-numeric value becomes: 3 for ``search`` and 1 for
    ``quick``, each verb's own CLI default. Lending ``quick`` ``search``'s 3
    would silently widen the cap past what the binary does on its own.
    """
    try:
        value = int(per_file)
    except (TypeError, ValueError):
        return default
    if value < 0:
        return 0
    if value > 100:
        return 100
    return value


def validate_detail(detail: str) -> str:
    """Validate the ``detail`` level; returns it unchanged when valid."""
    if detail not in ("paths", "snippet", "full"):
        raise EgrUsageError(
            f"invalid detail={detail!r}: must be one of "
            "'paths' | 'snippet' | 'full' "
            "(~1 KB / ~2 KB / ~19 KB per k=10 search respectively)"
        )
    return detail


def tail(text: str, limit: int = 2000) -> str:
    """Return the last ``limit`` characters of ``text`` (diagnostic tail)."""
    if len(text) <= limit:
        return text
    return text[-limit:]


def _timeout_from_env(name: str, default: float) -> float:
    """Read a positive-float timeout from ``name``; fall back to ``default``."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value <= 0:
        return default
    return value


def index_timeout_from_env(default: float = DEFAULT_INDEX_TIMEOUT_SECONDS) -> float:
    """Read ``EGR_MCP_INDEX_TIMEOUT`` (seconds); fall back to ``default``."""
    return _timeout_from_env("EGR_MCP_INDEX_TIMEOUT", default)


def quick_timeout_from_env(default: float = DEFAULT_QUICK_TIMEOUT_SECONDS) -> float:
    """Read ``EGR_MCP_QUICK_TIMEOUT`` (seconds); fall back to ``default``."""
    return _timeout_from_env("EGR_MCP_QUICK_TIMEOUT", default)


class EgrClient:
    """Subprocess wrapper around one egr front end at a fixed root.

    Instances are immutable after ``__init__``; the MCP layer constructs one at
    startup and injects it into every tool call, and tests construct their own.
    ``backend`` pins the front end; ``None`` resolves per call so
    ``EGR_MCP_BACKEND``/``EGR_BIN`` can change between calls.
    """

    def __init__(
        self, root: str | Path | None = None, backend: str | None = None
    ) -> None:
        self.root = (
            str(Path(root).expanduser().resolve())
            if root is not None
            else str(Path.cwd().resolve())
        )
        # Validate an explicit pin now, so a typo fails at construction.
        self.backend = None if backend is None else resolve_backend(backend)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"EgrClient(root={self.root!r}, backend={self.backend!r})"

    def _backend(self) -> str:
        """Resolve the backend for this call (a pinned value wins)."""
        return resolve_backend(self.backend)

    # ------------------------------------------------------------------
    # Core subprocess plumbing
    # ------------------------------------------------------------------

    def run_egr(
        self,
        args: list[str],
        root: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        pass_root: bool = True,
    ) -> dict[str, Any]:
        """Run ``egr --quiet --json <args>`` and return parsed JSON.

        :param args: subcommand and its flags (never includes ``--root``).
        :param root: index root; ``None`` means this client's default root.
        :param timeout: wall-clock seconds; raise on expiry, never retry.
        :param pass_root: ``False`` for commands whose target is explicit and
            which never read an index (``quick``); sending ``--root`` there
            would add a failure mode with no meaning.
        :raises EgrTimeoutError: on timeout (child killed).
        :raises EgrCommandError: on nonzero exit (hint attached).
        :raises EgrJsonError: on exit 0 with unparseable stdout.
        """
        if not isinstance(args, list) or not all(
            isinstance(a, str) for a in args
        ):
            raise EgrUsageError(
                "run_egr expects a list of str arguments, got "
                f"{args!r}"
            )
        backend = self._backend()
        verb = args[0] if args else ""
        # A verb this backend cannot run is named before spawning, so the agent
        # gets one actionable error instead of a traceback from below.
        ensure_verb_supported(backend, verb)
        ensure_version_ok(backend)
        command = [*backend_command(backend), "--quiet", "--json"]
        if pass_root:
            effective_root = self.root if root is None else root
            if effective_root:
                command += ["--root", effective_root]
        command += args
        env = child_env(backend)  # EGR_QUIET plus the port's PYTHONPATH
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
                f"egr executable not found at {command[0]} ({exc}); "
                "set EGR_BIN to the egr executable or EGR_MCP_BACKEND=pyegr"
            ) from exc
        stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
        if rc != 0:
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
            # Legacy quirk (egr <= 0.5.x): a --path-filtered search with no
            # hits printed this literal string instead of JSON, exit 0.
            # Current builds emit real JSON with an empty `results` array, so
            # this is compatibility for an old binary, not the main path.
            return {"no_results": True}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            # No repair here, deliberately. `egr status --json` once emitted one
            # surplus '}' whenever a daemon was resident (fixed in the binary at
            # 60932cb); a shim that heals a malformed envelope would also mask a
            # future regression of the same shape, which is the worse failure.
            # A broken wire format must fail loudly at the boundary.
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

    # ------------------------------------------------------------------
    # Typed facades over the subcommands
    # ------------------------------------------------------------------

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
        """Run ``egr search``; ``k`` clamped to 1..=100, ``detail`` validated."""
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

    def quick(
        self,
        query: str,
        path: str,
        k: int = 10,
        detail: str = "snippet",
        judge: str | None = None,
        per_file: int = DEFAULT_QUICK_PER_FILE,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Run ``egr quick``: index-free search over ``path``.

        No index is created or read — the tree is walked and ranked in-process
        and nothing persists. ``--root`` is deliberately not passed: the target
        is explicit and there is no index to resolve one against.

        ``judge`` is ``hs1`` (cross-encoder, the default the binary uses) or
        ``embedder`` (cosine rollback); ``None`` omits the flag so the binary's
        own default applies.

        ``per_file`` is the CLI's strict per-path cap (default
        :data:`DEFAULT_QUICK_PER_FILE` = 1, ``0`` disables). Unlike ``search``,
        ``quick`` drops the later chunks of a repeated path instead of
        backfilling, so the cap decides how many distinct answers fit in ``k``;
        the flag is omitted at the default so a call stays byte-identical to
        the pre-parameter argv.
        """
        detail = validate_detail(detail)
        clamped_k = clamp_k(k)
        clamped_pf = clamp_per_file(per_file, DEFAULT_QUICK_PER_FILE)
        if not str(path).strip():
            raise EgrUsageError(
                "quick requires a path: pass the file or folder to search "
                "(quick never reads an index, so the path is the corpus)"
            )
        if judge is not None and judge not in ("hs1", "embedder"):
            raise EgrUsageError(
                f"invalid judge={judge!r}: must be 'hs1' (cross-encoder, "
                "default) or 'embedder' (cosine rollback)"
            )
        if timeout is None:
            timeout = quick_timeout_from_env()
        args = ["quick", query, str(path), "--k", str(clamped_k), "--detail", detail]
        if judge is not None:
            args += ["--judge", judge]
        if clamped_pf != DEFAULT_QUICK_PER_FILE:
            args += ["--per-file", str(clamped_pf)]
        raw = self.run_egr(args=args, timeout=timeout, pass_root=False)
        return shape_quick_results(raw, clamped_k, detail)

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
        fleet: bool = False,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Run ``egr status`` (or ``--fleet``) plus the binary version.

        ``fleet=True`` lists every daemon in the default socket dirs: pid,
        uptime, RSS, requests served and the resident model table. Use it to
        see whether a daemon is warm before blaming latency. ``fleet=False``
        answers the per-root question (indexed? model? chunks?).

        The version is served from the one-per-binary probe cache rather than
        spawning a second process per call.
        """
        version = ensure_version_ok(self._backend())
        args = ["status"]
        if fleet:
            args.append("--fleet")
        raw = self.run_egr(args=args, root=root, timeout=timeout)
        if fleet:
            return shape_status_fleet(raw, version)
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
        """Return the selected backend's ``--version`` output, stripped."""
        backend = self._backend()
        try:
            return probe_version(
                backend_command(backend),
                timeout=timeout,
                env=child_env(backend) if backend == PYEGR else None,
            )
        except TimeoutError as exc:
            raise EgrTimeoutError(command=exc.args[0], timeout=exc.args[1]) from None

    # ------------------------------------------------------------------
    # Diagnostic / introspection helpers
    # ------------------------------------------------------------------

    def describe_startup(self) -> str:
        """One-line startup summary for the server's stderr log."""
        backend = self._backend()
        return (
            f"egr-mcp: backend={backend} command={backend_command(backend)[0]} "
            f"default_root={self.root} "
            f"index_timeout={rendered_seconds(index_timeout_from_env())}s "
            f"quick_timeout={rendered_seconds(quick_timeout_from_env())}s"
        )
