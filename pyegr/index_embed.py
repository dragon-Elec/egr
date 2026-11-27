"""Index-side embedders and the §9.8 token-budget policy.

Split out of ``pyegr/index.py`` at the seam that is real: WHO embeds (the stub,
or a named daemon resident) and WHAT FITS (a char cap is not a token cap) have
nothing to do with walking a tree, writing SQLite rows or rebuilding an EGR2
file. ``pyegr/index.py`` orchestrates; this module answers the two questions the
orchestrator cannot answer alone.

Port of ``src/embedder.rs``'s document half, ``src/remote/embed.rs``'s ceremony
rule and ``src/limits.rs``'s preflight. The preflight's table is duplicated from
Rust on purpose: there is no ``pyegr/limits.py`` yet, and the alternative —
proceeding with a cap the model will silently cut — is the one failure this
code exists to prevent.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from . import ceremony
from .ceremony import Kind
from .daemon import NO_DAEMON_HINT, Daemon, DaemonError, DaemonUnavailable
from .errors import CommandError
from .identity import IdentityError, known_model_id
from .models_root import ModelsRootError
from .stub_embedder import STUB_DIM, embed_text
from .wire import PingReply

#: Model-id prefixes, for the case where the weights are not on disk (a
#: worktree has no gitignored ``models/``), so the daemon's ``servable`` list is
#: the only identity source we have. Must agree with ``models::registry``.
_PREFIX = {"f2llm": "f2llm-80m-q8", "gemma": "gemma-2-q8"}

# ---------------------------------------------------------------------------
# §9.8 chunk-cap preflight
# ---------------------------------------------------------------------------

#: ``limits::CEREMONY_TOKENS``: the template prefix is inside the token budget.
CEREMONY_TOKENS = 32
#: ``limits::DEFAULT_TOKEN_LIMIT``.
DEFAULT_TOKEN_LIMIT = 2048
#: ``limits::table``: (model name, max_position_embeddings, chars/token FLOOR).
#: The floor is a measured minimum, not an average (src/limits.rs): 1.0 is the
#: smallest value that keeps the chunker's DEFAULT 2000-char cap legal.
_LIMITS: dict[str, tuple[str, int, float]] = {
    "f2llm": ("f2llm-80m", 40_960, 1.0),
    "gemma": ("gemma-2-q8", 262_144, 1.0),
}
_TOKEN_LIMIT_ENV = "EGR_MAX_TOKENS"
_ALLOW_TRUNCATION_ENV = "EGR_ALLOW_TRUNCATION"


def _allow_truncation() -> bool:
    raw = os.environ.get(_ALLOW_TRUNCATION_ENV)
    return raw is not None and raw != "0"


def _token_limit(backend: str) -> int | None:
    """The token cap this run applies, or ``None`` when the backend has none.

    ``EGR_MAX_TOKENS`` is the resolved flag/env/TOML tier (the CLI writes it
    before dispatch). An override that is not a number, is zero, or exceeds the
    model's positional ceiling is an error, never a silent clamp: clamping
    would run an inference the caller did not ask for.
    """
    entry = _LIMITS.get(backend)
    if entry is None:
        return None  # the stub hashes text; there is no tokenizer to cap
    name, ceiling, _floor = entry
    raw = os.environ.get(_TOKEN_LIMIT_ENV)
    if raw is None:
        return DEFAULT_TOKEN_LIMIT
    text = raw.strip()
    try:
        n = int(text)
    except ValueError:
        raise CommandError(
            f"{_TOKEN_LIMIT_ENV}={raw!r} is not a number (expected 1..={ceiling})"
        ) from None
    if n > ceiling:
        raise CommandError(
            f"{_TOKEN_LIMIT_ENV}={n} exceeds {name}'s positional ceiling "
            f"{ceiling} (max_position_embeddings) — the model cannot attend to a "
            "longer sequence. Use a value in 1..="
            f"{ceiling}."
        )
    if n < 1:
        raise CommandError(f"{_TOKEN_LIMIT_ENV}={n} is not a usable token limit")
    return n


def preflight(backend: str, cap_chars: int, *, via_daemon: bool) -> int | None:
    """Refuse a chunk cap that provably cannot fit the model. Returns the cap.

    A char cap is not a token cap, and a model's limit is in tokens; before
    0.9.0 a large cap silently cut every chunk's tail. The arithmetic is
    conservative (chars / the measured chars-per-token FLOOR), so it refuses
    rather than under-estimating.
    """
    limit = _token_limit(backend)
    if limit is None:
        return None
    entry = _LIMITS.get(backend)
    assert entry is not None  # `_token_limit` returned None otherwise
    name, ceiling, floor = entry
    max_safe = int((limit - CEREMONY_TOKENS) * floor)
    if _allow_truncation() or cap_chars <= max_safe:
        return limit
    body_tokens = math.ceil(cap_chars / floor)
    total = body_tokens + CEREMONY_TOKENS
    daemon_note = (
        " A daemon answered this invocation: `egr serve --stop` first if you want "
        "the new setting to take effect for it."
        if via_daemon
        else ""
    )
    raise CommandError(
        f"--chunk-max-chars {cap_chars} cannot fit the {name} token limit — "
        f"{cap_chars} chars / {floor:.1f} chars-per-token (worst measured) = "
        f"{body_tokens} tokens, + {CEREMONY_TOKENS} tokens of ceremony = {total} > "
        f"{limit}-token limit. Remedies: lower --chunk-max-chars to <= {max_safe} "
        f"chars; raise the limit with --max-tokens/{_TOKEN_LIMIT_ENV} (<= {ceiling}, "
        f"{name}'s max_position_embeddings — note that attention cost grows with "
        "the SQUARE of sequence length and --attention-units bounds the batch a row "
        "is packed into, not one oversized row); or opt into lossy embedding with "
        "--allow-truncation, which reports the count in `index --json` as "
        f'"truncated". A large chunk cap never silently raises a model\'s budget.{daemon_note}',
        hint="lower --chunk-max-chars, raise --max-tokens, or pass --allow-truncation",
    )


def cache_salt(backend: str, token_limit: int | None) -> str:
    """§9.8 rule 5: a vector made from a TRUNCATED text never keys the cache
    under the full text's key. Empty unless ``--allow-truncation`` is in effect,
    so no clean run's cache changes."""
    if not _allow_truncation() or token_limit is None:
        return ""
    return f"egr-truncated@{token_limit}|"


# ---------------------------------------------------------------------------
# embedders
# ---------------------------------------------------------------------------


class Embedder(Protocol):
    """The two calls the rebuild makes. Deliberately small: everything the
    index path needs is ``model_id``, ``dim``, the document ceremony and one
    batched forward pass."""

    model_id: str
    dim: int
    via_daemon: bool
    daemon_ms: int
    truncated: int
    #: Which runtime produced these vectors. ``"stub"`` needs no model and no
    #: daemon, so it is not a runtime either check accepts; a real index always
    #: says ``"ort"`` or ``"burn"``, and the marker is read back on every open.
    runtime: str

    def chunk_input(self, path: str, body: str) -> str: ...

    def embed_batch(self, texts: Sequence[str]) -> list[npt.NDArray[np.float32]]: ...


class StubEmbedder:
    """Deterministic, no model, no tokenizer: identical to the Rust stub.

    Not semantic by design; it exists so the whole pipeline (chunk, store,
    quantize, scan) can be exercised with a fixture that never drifts.
    """

    __slots__ = ("daemon_ms", "dim", "model_id", "runtime", "truncated", "via_daemon")

    def __init__(self) -> None:
        self.model_id = f"stub-{STUB_DIM}"
        self.dim = STUB_DIM
        self.via_daemon = False
        self.daemon_ms = 0
        self.truncated = 0
        self.runtime = "stub"

    def chunk_input(self, path: str, body: str) -> str:
        # The stub is a control arm: any prefix would be content it never saw.
        return body

    def embed_batch(self, texts: Sequence[str]) -> list[npt.NDArray[np.float32]]:
        return [embed_text(text) for text in texts]


class DaemonEmbedder:
    """One daemon resident, named by ``(model_id, runtime)``.

    The ceremony is applied HERE, client-side, and the daemon re-applies none:
    the §9.1 cache key is the blake3 of the string this class produces, so a
    daemon-side decoration could disagree with the key (see ``wire.EmbedRequest``).
    """

    __slots__ = (
        "daemon",
        "daemon_ms",
        "dim",
        "doc_title",
        "kind",
        "model_id",
        "runtime",
        "truncated",
        "via_daemon",
    )

    def __init__(
        self,
        daemon: Daemon,
        model_id: str,
        dim: int,
        runtime: str,
        kind: Kind,
        doc_title: str,
    ) -> None:
        self.daemon = daemon
        self.model_id = model_id
        self.dim = dim
        self.runtime = runtime
        self.kind = kind
        self.doc_title = doc_title
        self.via_daemon = True
        self.daemon_ms = 0
        self.truncated = 0

    def chunk_input(self, path: str, body: str) -> str:
        return ceremony.document(self.kind, self.doc_title, path, body)

    def embed_batch(self, texts: Sequence[str]) -> list[npt.NDArray[np.float32]]:
        started = time.perf_counter()
        reply = self.daemon.embed(
            tuple(texts),
            kind="document",
            model_id=self.model_id,
            runtime=self.runtime,
        )
        self.daemon_ms += int((time.perf_counter() - started) * 1000)
        self.truncated += reply.truncated
        if reply.dim != self.dim:
            raise CommandError(
                f"daemon answered dim {reply.dim}, expected {self.dim} for "
                f"{self.model_id} — this run would write mixed-width vectors",
                hint="stop the daemon (`egr serve --stop`) and retry",
            )
        return [
            np.asarray(row, dtype=np.float32).reshape(-1) for row in reply.vectors
        ]


def servable_choice(
    backend: str, ping: PingReply, runtime: str
) -> tuple[str, int] | None:
    """``(model_id, dim)`` for this backend/runtime from a ping, or ``None``."""
    wanted = _PREFIX.get(backend, backend)
    for row in ping.servable:
        if row.runtime != runtime:
            continue
        if row.model_id == wanted or row.model_id.startswith(wanted + ":"):
            return row.model_id, row.dim
    return None


def _seat_available(backend: str, ping: PingReply, runtime: str) -> bool:
    """Does this daemon advertise ``(backend, runtime)``?"""
    return servable_choice(backend, ping, runtime) is not None


def _resolve_seat(
    backend: str,
    ping: PingReply,
    explicit: str | None,
) -> tuple[str, str | None]:
    """The FRESH index's runtime, and a note to print once.

    Only a fresh index reaches here: an existing index's ``meta.runtime`` is
    the authority and ``runtime_gate.effective`` has already settled it. Order:

    1. an explicit ``--infer-runtime``/``EGR_INFER_RUNTIME`` wins;
    2. else burn when the daemon advertises ``(backend, "burn")`` — the fast arm
       (2.7x indexing at batch, ``infer/embedder_seat.rs``). The advertisement
       requires this build to support burn AND the burn weights to be staged;
       it does not prove the card has an adapter, so a box with no ICD fails
       loudly at the load (one JSON object naming the adapter) instead of
       silently writing ort vectors under a burn marker;
    3. else ort, the only CPU seat since burn lost its CPU device.

    Never returns ``None``: the request must name a runtime, or the daemon picks
    a default this front end did not choose.
    """
    if explicit:
        return explicit, None
    if _seat_available(backend, ping, "burn"):
        return "burn", (
            f"indexing {backend} on burn (Vulkan); "
            "`--infer-runtime ort` pins the CPU seat"
        )
    return "ort", None


def open_embedder(
    backend: str,
    *,
    runtime: str | None,
    no_daemon: bool,
    doc_title: str,
    note: Callable[[str], None] | None = None,
) -> Embedder:
    """Build the embedder this run will use, or fail naming what is missing.

    ``stub`` never touches a daemon (and never needs weights). Every real
    backend must find a daemon that advertises ``(model_id, runtime)``: the
    Rust client would spawn one, this front end has no in-process model to fall
    back to.

    ``runtime`` is the SEAT the caller already decided: an explicit pin, or an
    existing index's recorded runtime (``runtime_gate.effective``), which must
    not be re-decided here. ``None`` means a fresh index, resolved against what
    the daemon advertises. ``note`` receives the one stderr line that explains
    a default; the caller owns ``--quiet`` and the injected stream.
    """
    if backend == "stub":
        return StubEmbedder()
    if no_daemon:
        raise CommandError(
            f"--no-daemon cannot embed documents for `index`: '{backend}' needs a "
            "paged document embedder and this front end has none in process",
            hint="the one-shot child (`egr-gpu --oneshot`) answers Score only; start "
            "a daemon (`egr serve --detach`), or use `--embedder stub`, which needs "
            "no model",
        )
    try:
        known = known_model_id(backend)
    except (IdentityError, ModelsRootError):
        # No models directory or no weights (a worktree, a wheel-only install),
        # so the daemon's advertised identities are the only source. A prefix
        # match is safe here because the daemon carries the hash of what it
        # loaded.
        known = None
    daemon = Daemon.default()
    try:
        # `index` needs a document embedder. Attach, or start one — the Rust
        # front end's behaviour, and the only alternative is refusing to build an
        # index on a cold machine.
        daemon.ensure_running(idle_s=300)
        ping = daemon.probe()
    except DaemonUnavailable as exc:
        raise CommandError(
            f"no daemon for --embedder {backend}: {exc.message}",
            hint=NO_DAEMON_HINT,
        ) from exc
    except DaemonError as exc:
        raise CommandError(exc.message, hint=exc.hint) from exc
    seat, seat_note = _resolve_seat(backend, ping, runtime)
    if seat_note is not None and note is not None:
        note(seat_note)
    chosen = servable_choice(backend, ping, seat)
    if chosen is None:
        labels = ", ".join(ping.servable_labels()) or "(none advertised)"
        raise CommandError(
            f"daemon at {daemon.socket_path} serves no '{backend}' on runtime "
            f"'{seat}' (advertises: {labels})",
            hint="start a daemon for that model/runtime, or use `--embedder stub`",
        )
    model_id, dim = chosen
    if known is not None and known != model_id:
        raise CommandError(
            f"on-disk artifacts identify {backend} as '{known}' but the daemon "
            f"serves '{model_id}' — one of the two is stale",
            hint="restart the daemon (`egr serve --stop`) so it re-reads the weights",
        )
    kind = Kind.from_model_id(model_id)
    if not kind.is_embedder():
        raise CommandError(
            f"'{model_id}' is not an index embedder (a cross-encoder emits no "
            "vector)",
            hint="use --embedder f2llm or --embedder stub",
        )
    return DaemonEmbedder(daemon, model_id, dim, seat, kind, doc_title)


