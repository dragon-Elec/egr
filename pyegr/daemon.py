"""Connection lifecycle for the ``egr`` inference daemon (SPEC §7.0).

One request per connection: connect with a deadline, write one framed request,
read one framed reply, close. The socket path is resolved the way the Rust
client resolves it — ``--socket``/``EGR_SOCKET`` first, then
``$XDG_RUNTIME_DIR/egr/daemon.sock``, then ``/tmp/egr-<uid>/daemon.sock`` — so
this client and the daemon cannot disagree about where to meet.

**Auto-spawn is opt-in through :meth:`Daemon.ensure_running`.** The Rust client
spawns a daemon when none listens and falls back in-process if that fails; this
front end has no in-process model, so the spawn is the whole story: one
``egr-gpu serve --detach`` on OUR socket, then attach. A spawn that fails leaves
a typed :class:`DaemonUnavailable` naming the socket, the child's own reason and
the remedy, never a silent in-process load. `--no-daemon` is not this module's
business: `quick` then never constructs a `Daemon` at all — the static filter is
`pyegr/potion.py` and the judge is `pyegr/oneshot.py`.

The socket directory is deliberately NOT created here (unlike
``daemon::socket::resolve``, whose callers include ``serve``): a read must not
create state, and a client that made the directory would turn a typo into a
lively-looking ``running:false``.
"""

import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, cast

from . import wire
from .errors import CommandError

#: One fixed name for every model and runtime (multi-model daemon, 2026-11-20).
SOCKET_NAME = "daemon.sock"

_R = TypeVar("_R")

#: The Rust client's connect/ping deadline: ``RemoteEmbedder::connect`` sets a
#: 2 s read timeout on the socket it probes identity with. A daemon that cannot
#: answer a ping inside 2 s is not answering.
DEFAULT_TIMEOUT_S = 2.0

NO_DAEMON_HINT = (
    "start one with `egr serve` (or `egr serve --detach`), or run the command "
    "with the Rust oracle / `--embedder stub`"
)


class DaemonError(CommandError):
    """Base for every failure reaching the daemon."""


class DaemonUnavailable(DaemonError):
    """Nothing is listening at the resolved socket path."""

    def __init__(self, socket_path: Path, reason: str) -> None:
        super().__init__(
            f"no daemon at {socket_path} ({reason})", hint=NO_DAEMON_HINT
        )
        self.socket_path = socket_path


class DaemonTimeout(DaemonError):
    """The daemon accepted the connection but did not answer inside the deadline.

    Deliberately distinct from :class:`DaemonUnavailable`: the daemon is alive
    and was probably working, which is the opposite of absent
    (``remote::is_timeout`` says the same thing on the Rust side).
    """


class DaemonProtocol(DaemonError):
    """Bytes arrived but they are not a valid reply frame."""


class DaemonRefused(DaemonError):
    """The daemon answered with its structured ``{"error": ...}`` object."""

    def __init__(self, refusal: wire.ErrorReply, *, op: str) -> None:
        self.refusal = refusal
        # Permanent vs transient decides the advice, exactly as in
        # `remote/score.rs`: a permanent refusal fails the same way in-process,
        # so "retry / --no-daemon" would be wrong advice (constraint 6).
        suffix = (
            f" — permanent: {refusal.message}"
            if refusal.is_permanent
            else f": {refusal.message}"
        )
        super().__init__(
            f"daemon refused the {op} request{suffix}",
            hint=refusal.hint or "the daemon declined the request",
        )

    @property
    def is_busy(self) -> bool:
        return self.refusal.is_busy

    @property
    def is_permanent(self) -> bool:
        return self.refusal.is_permanent


def tmp_dir() -> Path:
    """``/tmp/egr-<uid>``: the fallback socket home (``daemon::socket::tmp_dir``)."""
    return Path(f"/tmp/egr-{os.geteuid()}")


def resolve_socket(explicit: Path | str | None = None) -> Path:
    """The daemon socket path, in the oracle's precedence order.

    1. an explicit path (the ``--socket`` flag, or a caller's choice);
    2. ``$EGR_SOCKET``;
    3. ``$XDG_RUNTIME_DIR/egr/daemon.sock`` when the variable is set;
    4. ``/tmp/egr-<uid>/daemon.sock``.

    Step 3 does not test writability the way ``daemon::socket::resolve`` does,
    because it does not create anything: if the directory is unusable the
    daemon that was started would have fallen back to ``/tmp`` and this client
    would get a clean "no daemon" from the XDG path. Creating the directory
    here to find out would violate the no-state-on-read rule.
    """
    if explicit is not None:
        return Path(explicit)
    env = os.environ.get("EGR_SOCKET")
    if env:
        return Path(env)
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "egr" / SOCKET_NAME
    return tmp_dir() / SOCKET_NAME


def embed_timeout(texts: tuple[str, ...] | list[str]) -> float:
    """Deadline for one embed round trip, proportional to the payload.

    Port of ``remote::embed::embed_timeout``: a fixed 30 s was sized on a single
    query and then applied to an index page of 64 chunks (~23.2 s measured at
    1,935 tok/s), so the floor stays 30 s and the payload widens it at
    bytes/3 / 480 tok/s — 4x slower than the measured throughput. An unset
    ``EGR_TEST_EMBED_TIMEOUT_MS`` is the production formula; the variable is a
    test seam that never applies on a normal run.
    """
    override = os.environ.get("EGR_TEST_EMBED_TIMEOUT_MS")
    if override is not None:
        try:
            return int(override) / 1000.0
        except ValueError:
            # A malformed seam is a test bug, not a policy: say so instead of
            # silently using the production deadline and hanging the test.
            raise DaemonError(
                f"EGR_TEST_EMBED_TIMEOUT_MS must be an integer (got {override!r})"
            ) from None
    approx_tokens = sum(len(text.encode("utf-8")) // 3 for text in texts)
    return float(max(30, approx_tokens // 480))


def score_timeout(documents: tuple[str, ...] | list[str]) -> float:
    """Port of ``remote::score::score_timeout``: 30 s plus 2 s per document."""
    return float(30 + 2 * len(documents))


@dataclass(slots=True)
class Daemon:
    """A daemon endpoint. Cheap to construct; one connection per request."""

    socket_path: Path
    timeout: float = DEFAULT_TIMEOUT_S

    @classmethod
    def default(cls) -> "Daemon":
        """The endpoint this process would talk to without a ``--socket``."""
        return cls(resolve_socket())

    # -- lifecycle ---------------------------------------------------------

    def ensure_running(self, *, idle_s: int = 300) -> None:
        """Attach if a daemon answers, else start one and attach.

        The Rust front end has always done this, and a front end that refuses on
        a cold machine is a worse product than one that pays ~1 s once: the
        daemon is the anti-flood device, not an optional extra (AGENTS
        constraint 1). Spawned with ``--no-warm`` because warming costs 2-3 s
        against a 5 s spawn budget, and with OUR socket so a test or a lane never
        lands on the developer's default one.

        A failed first probe is swallowed because it is the answer the spawn
        exists to fix — that is the whole point of attach-then-start. The race
        against another client is harmless by construction: ``serve --detach``
        reports the existing daemon and exits 0, and a daemon inside its
        ``bind()→listen()`` window answers ``ECONNREFUSED`` to the loser's probe
        while the wait loop polls. If the child exits nonzero, its own stderr is
        carried into the timeout refusal instead of being dropped.

        ``EGR_NO_DAEMON`` opts out and is honoured by the caller as "one-shot or
        nothing"; this method does not read it, because its name would then mean
        two different things.
        """
        try:
            self.probe()
            return
        except DaemonUnavailable:
            pass
        from .commands.serve_cmd import resolve_gpu_binary

        gpu = resolve_gpu_binary()
        try:
            spawned = subprocess.run(
                [
                    gpu,
                    "serve",
                    "--detach",
                    "--no-warm",
                    "--idle",
                    str(idle_s),
                    "--socket",
                    str(self.socket_path),
                ],
                check=False,
                capture_output=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise DaemonUnavailable(self.socket_path, f"spawn failed: {exc}") from exc
        # Kept for the refusal below: "spawned but never answered" without the
        # child's own words is the silent-failure shape constraint 6 forbids.
        why = (spawned.stderr or spawned.stdout or b"").decode(
            "utf-8", "replace"
        ).strip()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                self.probe()
                return
            except DaemonUnavailable:
                time.sleep(0.1)
        reason = f"spawned but never answered within 10s (child exit {spawned.returncode})"
        if why:
            reason += f": {why.splitlines()[-1]}"
        raise DaemonUnavailable(self.socket_path, reason)

    # -- transport ---------------------------------------------------------

    def round_trip(
        self, request: wire.Request, *, timeout: float | None = None
    ) -> wire.Response:
        """Send one request and decode one reply. Never retries, never spawns.

        A structured ``{"error": ...}`` reply is RETURNED, not raised: the
        caller decides whether a refusal is fatal, fallback-eligible or noise.
        The typed helpers below raise it as :class:`DaemonRefused`.
        """
        deadline = self.timeout if timeout is None else timeout
        payload = wire.encode_frame(request)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(deadline)
                sock.connect(str(self.socket_path))
                sock.sendall(payload)
                body = wire.read_frame(sock)
        except (FileNotFoundError, ConnectionRefusedError, NotADirectoryError) as exc:
            raise DaemonUnavailable(self.socket_path, exc.__class__.__name__) from exc
        except PermissionError as exc:
            raise DaemonUnavailable(
                self.socket_path, "permission denied (socket is 0600 and owns its user)"
            ) from exc
        except TimeoutError as exc:
            raise DaemonTimeout(
                f"daemon at {self.socket_path} did not answer within {deadline:g}s "
                "— it may still be loading a model",
                hint="retry; a cold model load costs ~578 ms and a queued page can "
                "take longer than the connect deadline",
            ) from exc
        except ConnectionError as exc:
            raise DaemonProtocol(
                f"daemon at {self.socket_path} closed the connection mid-request: {exc}",
                hint="the daemon may have exited; check `egr status` and restart it",
            ) from exc
        except wire.WireError as exc:
            raise DaemonProtocol(
                f"daemon at {self.socket_path} sent a malformed frame: {exc}",
                hint="this client and that daemon disagree about the protocol; "
                "stop the daemon (`egr serve --stop`) and retry",
            ) from exc
        except OSError as exc:
            raise DaemonUnavailable(self.socket_path, str(exc)) from exc
        try:
            return wire.decode_response(body)
        except wire.WireError as exc:
            raise DaemonProtocol(
                f"daemon at {self.socket_path} sent an undecodable reply: {exc}",
                hint="this client and that daemon disagree about the protocol; "
                "stop the daemon (`egr serve --stop`) and retry",
            ) from exc

    # -- typed operations --------------------------------------------------

    def ping(self) -> wire.PingReply:
        """Identity, servable models and residents in one round trip."""
        reply = self._expect(self.round_trip(wire.PingRequest()), wire.PingReply, "ping")
        return reply

    def probe(self) -> wire.PingReply:
        """Alias for :meth:`ping`, named for the question callers ask.

        "What can this daemon actually load?" is `servable` plus `residents`;
        a caller should not have to know that arrives on the ping reply.
        """
        return self.ping()

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: wire.EmbedKind = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> wire.EmbedReply:
        """N texts → N vectors. Empty input is answered locally, as in Rust."""
        items = tuple(texts)
        if not items:
            return wire.EmbedReply(vectors=(), dim=0)
        request = wire.EmbedRequest(
            texts=items, kind=kind, model_id=model_id, runtime=runtime
        )
        reply = self._expect(
            self.round_trip(request, timeout=timeout or embed_timeout(items)),
            wire.EmbedReply,
            "embed",
        )
        if reply.dim and any(len(row) != reply.dim for row in reply.vectors):
            raise DaemonProtocol(
                f"daemon answered vectors of mixed width for dim {reply.dim}",
                hint="this is a daemon bug; restart it and retry",
            )
        if len(reply.vectors) != len(items):
            raise DaemonProtocol(
                f"daemon answered {len(reply.vectors)} vectors for {len(items)} texts",
                hint="this is a daemon bug; restart it and retry",
            )
        return reply

    def score(
        self,
        query: str,
        documents: tuple[str, ...] | list[str],
        *,
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> wire.ScoreReply:
        """One raw logit per ``(query, document)`` pair, in request order."""
        items = tuple(documents)
        request = wire.ScoreRequest(
            query=query, documents=items, model_id=model_id, runtime=runtime
        )
        reply = self._expect(
            self.round_trip(request, timeout=timeout or score_timeout(items)),
            wire.ScoreReply,
            "score",
        )
        if len(reply.scores) != len(items):
            raise DaemonProtocol(
                f"daemon answered {len(reply.scores)} logits for {len(items)} documents",
                hint="this is a daemon bug; restart it and retry",
            )
        return reply

    def stats(self) -> wire.StatsReply:
        return self._expect(
            self.round_trip(wire.StatsRequest()), wire.StatsReply, "stats"
        )

    def shutdown(self) -> wire.ShutdownReply:
        reply = self._expect(
            self.round_trip(wire.ShutdownRequest()), wire.ShutdownReply, "shutdown"
        )
        if not reply.ok:
            raise DaemonRefused(wire.ErrorReply("daemon refused to stop", ""), op="shutdown")
        return reply

    # -- helpers -----------------------------------------------------------

    def _expect(self, reply: wire.Response, want: type[_R], op: str) -> _R:
        """Narrow one reply to its expected shape, or say what arrived.

        An ``error`` reply becomes :class:`DaemonRefused`; any other mismatch
        means the two sides disagree about the protocol, which is a hard error.
        """
        if isinstance(reply, wire.ErrorReply):
            raise DaemonRefused(reply, op=op)
        if not isinstance(reply, want):
            raise DaemonProtocol(
                f"unexpected {op} reply: {type(reply).__name__}",
                hint="this client and that daemon disagree about the protocol; "
                "stop the daemon (`egr serve --stop`) and retry",
            )
        return cast(_R, reply)


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "Daemon",
    "DaemonError",
    "DaemonProtocol",
    "DaemonRefused",
    "DaemonTimeout",
    "DaemonUnavailable",
    "NO_DAEMON_HINT",
    "SOCKET_NAME",
    "embed_timeout",
    "resolve_socket",
    "score_timeout",
    "tmp_dir",
]
