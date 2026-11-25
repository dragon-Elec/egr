"""Client side of the ``egr serve`` wire protocol (SPEC §7.0, ``src/proto.rs``).

Framing: a 4-byte big-endian u32 length prefix, then UTF-8 JSON. One frame in
each direction, and one request per connection — the daemon keeps no per-client
state, so a persistent connection would buy nothing.

Two decisions here are parity requirements rather than taste:

* **Requests are encoded by hand, not with ``json.dumps``.** The oracle's
  writer (``commands::json_str``) escapes ``"``, ``\\``, ``\\n``, ``\\r``,
  ``\\t`` and every other C0 byte as ``\\u00XX``. ``json.dumps`` additionally
  spells backspace/form-feed as ``\\b``/``\\f`` and escapes characters the
  oracle emits raw, so it cannot produce the same bytes. The framing gate is
  byte-for-byte, so ``json_str`` below is a direct port of the escapers' rules
  and field order.
* **Messages are slotted frozen dataclasses, not pydantic models.** Decoding
  has to be as LENIENT as the Rust decoder or this client refuses frames the
  oracle accepts: an absent ``servable``/``residents`` means empty, an absent
  ``truncated`` means 0, an unfamiliar resident ``kind`` is kept as
  ``"resident"``, and a resident row missing its name is dropped rather than
  failing the whole reply. pydantic's value is strict validation of untrusted
  shapes; here strictness *is* the parity break. The process boundary still
  gets a typed model — just one whose decoder mirrors the oracle's.

Error permanence is NOT a status code: the wire has none. It rides in the
``hint`` string, and that is the cross-binary contract the Rust client relies
on (``src/daemon/worker.rs`` builds the two hints, ``src/remote/score.rs``
branches on them). :attr:`ErrorReply.kind` reproduces the same tests.
"""

import struct
from dataclasses import dataclass
from typing import Literal, Protocol

PROTO_VERSION = 1

#: Upper bound on one frame, from ``proto::MAX_FRAME``: the largest legitimate
#: request is 64 chunks × 2000 chars and the largest reply ~1 MB of floats, so
#: 64 MiB is headroom that still refuses a 4 GB allocation.
MAX_FRAME = 64 * 1024 * 1024

#: Largest number of texts one ``embed`` may carry (``proto::MAX_TEXTS``).
MAX_TEXTS = 1024

type EmbedKind = Literal["query", "document"]

#: The daemon's transient embed hint (``daemon/worker.rs``, dispatcher).
TRANSIENT_EMBED_HINT = (
    "the daemon could not open an embedder; the client falls back in-process"
)
#: The daemon's transient score hint (``daemon/worker.rs``, score arm).
TRANSIENT_SCORE_HINT = "the client scores in-process for this run"
#: The capacity refusal's marker, matched in the MESSAGE not the hint
#: (``remote/lifecycle.rs::is_busy``). It is a fallback-eligible refusal: the
#: daemon answered immediately and said it has no lane, which is not a
#: correctness disagreement.
BUSY_EMBED_MARKER = "embed queue is full"
#: What the daemon sends when it has no actionable hint for a permanent refusal.
PERMANENT_FALLBACK_HINT = "this refusal will not change by retrying"


class WireError(Exception):
    """A frame or payload violates the protocol; the bytes are unusable.

    Distinct from a transported ``ErrorReply``: this is "the peer is not
    speaking egr", not "the daemon declined the work".
    """


# ---------------------------------------------------------------------------
# JSON string escaping (port of ``commands::json_str``)
# ---------------------------------------------------------------------------


def json_str(value: str) -> str:
    """Quote and escape exactly as the oracle's writer does.

    Only the five named escapes plus ``\\u00XX`` for other C0 bytes; everything
    else, including non-ASCII and DEL, is emitted raw. That is narrower than
    ``json.dumps`` and is what makes request bytes comparable at all.
    """
    out: list[str] = ['"']
    for ch in value:
        match ch:
            case '"':
                out.append('\\"')
            case "\\":
                out.append("\\\\")
            case "\n":
                out.append("\\n")
            case "\r":
                out.append("\\r")
            case "\t":
                out.append("\\t")
            case _ if ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
            case _:
                out.append(ch)
    out.append('"')
    return "".join(out)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EmbedRequest:
    """N texts → N vectors. ``texts`` are already ceremony-decorated.

    ``kind`` travels for routing/diagnostics only; the daemon never re-applies
    ceremony, because any decision it made could disagree with the client's
    §9.1 cache key.
    """

    texts: tuple[str, ...]
    kind: EmbedKind = "document"
    model_id: str | None = None
    runtime: str | None = None


@dataclass(frozen=True, slots=True)
class ScoreRequest:
    """Cross-encoder: one scalar per ``(query, document)`` pair."""

    query: str
    documents: tuple[str, ...]
    model_id: str | None = None
    runtime: str | None = None


@dataclass(frozen=True, slots=True)
class PingRequest:
    pass


@dataclass(frozen=True, slots=True)
class StatsRequest:
    pass


@dataclass(frozen=True, slots=True)
class ShutdownRequest:
    pass


type Request = EmbedRequest | ScoreRequest | PingRequest | StatsRequest | ShutdownRequest


def encode_request(request: Request) -> str:
    """One request body, byte-for-byte what ``proto::encode_request`` emits.

    Field order is the oracle's conditional order, which is not the same on
    both sides: ``embed`` writes ``kind``, then ``runtime``, then ``model_id``;
    ``score`` writes ``model_id`` before ``runtime``. A dict-based encoder
    would have to remember that, so this stays explicit.
    """
    match request:
        case EmbedRequest(texts=texts, kind=kind, model_id=model_id, runtime=runtime):
            if kind not in ("query", "document"):
                raise WireError(f'kind must be "query" or "document" (got {kind!r})')
            if len(texts) > MAX_TEXTS:
                raise WireError(f"too many texts: {len(texts)} (limit {MAX_TEXTS})")
            body = f'{{"v":{PROTO_VERSION},"op":"embed","kind":{json_str(kind)}'
            if runtime is not None:
                body += f',"runtime":{json_str(runtime)}'
            if model_id is not None:
                body += f',"model_id":{json_str(model_id)}'
            body += ',"texts":['
            body += ",".join(json_str(text) for text in texts)
            return body + "]}"
        case ScoreRequest(
            query=query, documents=documents, model_id=model_id, runtime=runtime
        ):
            if len(documents) > MAX_TEXTS:
                raise WireError(f"too many documents: {len(documents)} (limit {MAX_TEXTS})")
            body = f'{{"v":{PROTO_VERSION},"op":"score"'
            if model_id is not None:
                body += f',"model_id":{json_str(model_id)}'
            if runtime is not None:
                body += f',"runtime":{json_str(runtime)}'
            body += f',"query":{json_str(query)},"documents":['
            body += ",".join(json_str(doc) for doc in documents)
            return body + "]}"
        case PingRequest():
            return f'{{"v":{PROTO_VERSION},"op":"ping"}}'
        case StatsRequest():
            return f'{{"v":{PROTO_VERSION},"op":"stats"}}'
        case ShutdownRequest():
            return f'{{"v":{PROTO_VERSION},"op":"shutdown"}}'
    raise WireError(f"unknown request type {type(request).__name__}")


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EmbedReply:
    #: ``(row, component)`` floats. Python holds f64 after the JSON decode; a
    #: cast to f32 restores the exact bits the daemon sent, because the oracle
    #: writes the shortest decimal that round-trips an f32.
    vectors: tuple[tuple[float, ...], ...]
    dim: int
    #: Texts the daemon's token cap cut in THIS batch (§9.8). The daemon only
    #: reports; the caller owns the refuse-unless-allowed policy.
    truncated: int = 0


@dataclass(frozen=True, slots=True)
class ScoreReply:
    scores: tuple[float, ...]
    truncated: int = 0


@dataclass(frozen=True, slots=True)
class ServableModel:
    """One embedder identity this daemon could load on demand."""

    model_id: str
    dim: int
    runtime: str


@dataclass(frozen=True, slots=True)
class Resident:
    """What is loaded RIGHT NOW. ``runtime`` is part of the residency key."""

    model: str
    kind: str
    model_id: str
    runtime: str
    idle_s: int


@dataclass(frozen=True, slots=True)
class PingReply:
    version: str
    model_id: str
    pid: int
    uptime_s: int
    dim: int
    servable: tuple[ServableModel, ...] = ()
    residents: tuple[Resident, ...] = ()

    def can_serve(self, model_id: str, runtime: str = "ort") -> bool:
        """Whether this daemon advertises ``(model_id, runtime)``.

        Pre-``servable`` daemons report an empty list; there the single
        ``model_id`` really is all the daemon can serve, so the strict equality
        rule is the true answer (``RemoteEmbedder::connect``).
        """
        if not self.servable:
            return self.model_id == model_id
        return any(
            row.model_id == model_id and row.runtime == runtime for row in self.servable
        )

    def holds(self, model_id: str) -> bool:
        """Whether ``model_id`` is loaded (warm) right now."""
        return any(row.model_id == model_id for row in self.residents)

    def servable_labels(self) -> list[str]:
        """``["id (runtime)", ...]`` for a refusal that names what IS held."""
        return [f"{row.model_id} ({row.runtime})" for row in self.servable]


@dataclass(frozen=True, slots=True)
class StatsReply:
    pid: int
    uptime_s: int
    rss_mb: int
    requests_served: int
    model_id: str
    residents: tuple[Resident, ...] = ()


@dataclass(frozen=True, slots=True)
class ShutdownReply:
    ok: bool


@dataclass(frozen=True, slots=True)
class ErrorReply:
    """The daemon's structured refusal. ``message`` and ``hint`` are its text."""

    message: str
    hint: str

    @property
    def kind(self) -> Literal["busy", "transient", "permanent"]:
        """Which fallback class the Rust client would put this in.

        Order matters and mirrors the call sites: the busy marker is checked
        first (it is a capacity signal), then the two transient hints the
        worker emits, and everything else is permanent — including caller
        bugs like "embed request with no texts", where retrying cannot help
        either.
        """
        if BUSY_EMBED_MARKER in self.message:
            return "busy"
        if TRANSIENT_SCORE_HINT in self.hint:
            return "transient"
        if "falls back in-process" in self.hint:
            return "transient"
        return "permanent"

    @property
    def is_busy(self) -> bool:
        return self.kind == "busy"

    @property
    def is_transient(self) -> bool:
        return self.kind == "transient"

    @property
    def is_permanent(self) -> bool:
        return self.kind == "permanent"


type Response = (
    EmbedReply | ScoreReply | PingReply | StatsReply | ShutdownReply | ErrorReply
)


def _field(obj: dict[str, object], name: str) -> object | None:
    return obj.get(name)


def _text(obj: dict[str, object], name: str) -> str:
    value = obj.get(name)
    return value if isinstance(value, str) else ""


def _number(obj: dict[str, object], name: str) -> int:
    value = obj.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _required_number(obj: dict[str, object], name: str, what: str) -> int:
    value = obj.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WireError(f"{what} has no numeric {name!r}")
    return int(value)


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def _decode_servable(value: object) -> tuple[ServableModel, ...]:
    """Absent/wrongly-shaped is EMPTY; a row without ``model_id`` is dropped."""
    out: list[ServableModel] = []
    for row in _rows(value):
        model_id = row.get("model_id")
        if not isinstance(model_id, str):
            continue
        runtime = "burn" if row.get("runtime") == "burn" else "ort"
        out.append(
            ServableModel(model_id=model_id, dim=_number(row, "dim"), runtime=runtime)
        )
    return tuple(out)


def _decode_residents(value: object) -> tuple[Resident, ...]:
    """An unfamiliar ``kind`` reads as ``resident``, never dropped: the table
    exists to say what is loaded, and hiding an entry makes a newer daemon look
    emptier than it is."""
    out: list[Resident] = []
    for row in _rows(value):
        model = row.get("model")
        model_id = row.get("model_id")
        if not isinstance(model, str) or not isinstance(model_id, str):
            continue
        raw_kind = row.get("kind")
        kind = (
            raw_kind
            if isinstance(raw_kind, str) and raw_kind in ("embedder", "scorer")
            else "resident"
        )
        runtime = "burn" if row.get("runtime") == "burn" else "ort"
        out.append(
            Resident(
                model=model,
                kind=kind,
                model_id=model_id,
                runtime=runtime,
                idle_s=_number(row, "idle_s"),
            )
        )
    return tuple(out)


def decode_response(body: bytes) -> Response:
    """Decode one reply frame, dispatching on the key that identifies it.

    The order of the branches is the oracle's (``proto::decode_response``), and
    the leniency is deliberate: the additive fields (``servable``,
    ``residents``, ``truncated``) are optional so an older daemon still works.
    """
    import json

    try:
        text = body.decode("utf-8")
        decoded = json.loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise WireError(f"response is not UTF-8 JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise WireError("response must be a JSON object")

    error = decoded.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise WireError('"error" must be an object')
        return ErrorReply(message=_text(error, "message"), hint=_text(error, "hint"))

    if "vectors" in decoded:
        rows = decoded["vectors"]
        if not isinstance(rows, list):
            raise WireError('"vectors" must be an array')
        vectors: list[tuple[float, ...]] = []
        for i, row in enumerate(rows):
            if not isinstance(row, list):
                raise WireError(f"vectors[{i}] must be an array")
            values: list[float] = []
            for j, item in enumerate(row):
                if isinstance(item, bool) or not isinstance(item, (int, float)):
                    raise WireError(f"vectors[{i}][{j}] must be a number")
                values.append(float(item))
            vectors.append(tuple(values))
        return EmbedReply(
            vectors=tuple(vectors),
            dim=_required_number(decoded, "dim", "embed response"),
            truncated=_number(decoded, "truncated"),
        )

    if "scores" in decoded:
        rows = decoded["scores"]
        if not isinstance(rows, list):
            raise WireError('"scores" must be an array')
        scores: list[float] = []
        for i, item in enumerate(rows):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise WireError(f"scores[{i}] must be a number")
            scores.append(float(item))
        return ScoreReply(
            scores=tuple(scores), truncated=_number(decoded, "truncated")
        )

    if "ok" in decoded:
        return ShutdownReply(ok=decoded["ok"] is True)

    if "version" in decoded:
        return PingReply(
            version=_text(decoded, "version"),
            model_id=_text(decoded, "model_id"),
            pid=_number(decoded, "pid"),
            uptime_s=_number(decoded, "uptime_s"),
            dim=_number(decoded, "dim"),
            servable=_decode_servable(_field(decoded, "servable")),
            residents=_decode_residents(_field(decoded, "residents")),
        )

    if "requests_served" in decoded:
        return StatsReply(
            pid=_number(decoded, "pid"),
            uptime_s=_number(decoded, "uptime_s"),
            rss_mb=_number(decoded, "rss_mb"),
            requests_served=_number(decoded, "requests_served"),
            model_id=_text(decoded, "model_id"),
            residents=_decode_residents(_field(decoded, "residents")),
        )

    raise WireError(f"unrecognised response object: {text[:200]}")


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------


def frame(body: bytes) -> bytes:
    """``struct.pack(">I", len) + body``, refusing an oversized frame first."""
    if not body:
        raise WireError("empty frame (protocol violation)")
    if len(body) > MAX_FRAME:
        raise WireError(f"frame too large: {len(body)} bytes (limit {MAX_FRAME})")
    return struct.pack(">I", len(body)) + body


class _RecvStream(Protocol):
    """The only socket capability framing needs, so tests can pass a fake."""

    def recv(self, size: int, /) -> bytes: ...


def encode_frame(request: Request) -> bytes:
    """One request, ready to ``sendall``: length prefix plus JSON body."""
    return frame(encode_request(request).encode("utf-8"))


def read_frame(stream: _RecvStream) -> bytes:
    """Read one frame from a socket; a peer that never spoke is an error.

    Mirrors ``proto::read_frame``: the client side treats "closed before any
    byte" as a failed call, while the server side treats it as a hang-up.
    """
    body = read_frame_or_eof(stream)
    if body is None:
        raise WireError("connection closed before any request/response was sent")
    return body


def read_frame_or_eof(stream: _RecvStream) -> bytes | None:
    """Read one frame, or ``None`` when the peer closed before sending a byte.

    ``stream`` is any object with ``recv(n) -> bytes``. A partial length prefix
    or a short body is a truncation, not an EOF, and stays an error.
    """
    recv = stream.recv
    header = bytearray()
    while len(header) < 4:
        piece = recv(4 - len(header))
        if not piece:
            break
        header.extend(piece)
    if not header:
        return None
    if len(header) != 4:
        raise WireError(f"truncated frame length ({len(header)} of 4 bytes read)")
    (length,) = struct.unpack(">I", bytes(header))
    if length == 0:
        raise WireError("empty frame (protocol violation)")
    if length > MAX_FRAME:
        raise WireError(
            f"declared frame length {length} exceeds limit {MAX_FRAME} — "
            "refusing to allocate"
        )
    body = bytearray()
    while len(body) < length:
        piece = recv(length - len(body))
        if not piece:
            raise WireError("read frame body (truncated frame)")
        body.extend(piece)
    return bytes(body)


__all__ = [
    "BUSY_EMBED_MARKER",
    "EmbedReply",
    "EmbedRequest",
    "ErrorReply",
    "MAX_FRAME",
    "MAX_TEXTS",
    "PERMANENT_FALLBACK_HINT",
    "PROTO_VERSION",
    "PingReply",
    "PingRequest",
    "Resident",
    "Response",
    "ScoreReply",
    "ScoreRequest",
    "ServableModel",
    "ShutdownReply",
    "ShutdownRequest",
    "StatsReply",
    "StatsRequest",
    "TRANSIENT_EMBED_HINT",
    "TRANSIENT_SCORE_HINT",
    "WireError",
    "decode_response",
    "encode_frame",
    "encode_request",
    "frame",
    "json_str",
    "read_frame",
    "read_frame_or_eof",
]
