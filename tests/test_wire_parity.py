"""Framing and decoding parity for the daemon wire protocol.

The gate is byte-for-byte: ``tests/fixtures/wire/frames.json`` holds the frames
a unix-socket proxy recorded while the Rust 0.9.1 client talked to a real
daemon (``tools/capture_wire_frames.py``). Rebuilding the same request from
:mod:`pyegr.wire` must reproduce those bytes exactly, because the Rust client's
fallback policy and the §9.1 cache key both depend on the payload being the
same string the daemon has always seen.

The reply half asserts the *leniency* the Rust decoder has: additive fields may
be absent, an unfamiliar resident kind is kept, a malformed row is dropped, and
permanence is read out of the hint string (the wire carries no status codes).
"""

import json
import struct
from pathlib import Path
from typing import Any, Sequence, cast

import pytest

from pyegr import wire

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wire" / "frames.json"
F2LLM_ID = "f2llm-80m-q8:0353bb5e2d78444a:ce977380530921bc"


@pytest.fixture(scope="module")
def frames() -> dict[str, dict[str, str]]:
    payload = json.loads(FIXTURE.read_text())
    return payload["frames"]


@pytest.fixture(scope="module")
def fixture_doc() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


class FakeStream:
    """A socket-shaped reader over fixed bytes, for framing unit tests."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0

    def recv(self, size: int, /) -> bytes:
        piece = self.data[self.offset : self.offset + size]
        self.offset += len(piece)
        return piece


# ---------------------------------------------------------------------------
# requests: the captured bytes
# ---------------------------------------------------------------------------


def _embed_text_of(name: str, frames: dict[str, dict[str, str]]) -> str:
    return json.loads(frames[name]["request_text"])["texts"][0]


def test_ping_request_matches_the_captured_client(frames: dict[str, dict[str, str]]) -> None:
    expected = bytes.fromhex(frames["search_ping"]["request_hex"])
    assert wire.encode_request(wire.PingRequest()).encode() == expected


def test_stats_request_matches_the_captured_client(frames: dict[str, dict[str, str]]) -> None:
    expected = bytes.fromhex(frames["status_stats"]["request_hex"])
    assert wire.encode_request(wire.StatsRequest()).encode() == expected


def test_stub_embed_request_matches_the_captured_client(
    frames: dict[str, dict[str, str]]
) -> None:
    """The stub applies no ceremony, so ``kind`` is ``document`` even for a query.

    That is ``ceremony_is_query``'s documented exception, not a bug: the tag is
    diagnostics only, and the daemon never re-applies ceremony.
    """
    request = wire.EmbedRequest(
        texts=(_embed_text_of("search_embed", frames),),
        kind="document",
        model_id="stub-256",
        runtime="ort",
    )
    expected = bytes.fromhex(frames["search_embed"]["request_hex"])
    assert wire.encode_request(request).encode() == expected


def test_f2llm_embed_request_matches_the_captured_client(
    frames: dict[str, dict[str, str]]
) -> None:
    """The real model id, the ceremony-decorated text and its escaped newlines."""
    request = wire.EmbedRequest(
        texts=(_embed_text_of("index_embed", frames),),
        kind="document",
        model_id=F2LLM_ID,
        runtime="ort",
    )
    expected = bytes.fromhex(frames["index_embed"]["request_hex"])
    assert wire.encode_request(request).encode() == expected


def test_unknown_model_embed_request_matches_the_captured_client(
    frames: dict[str, dict[str, str]]
) -> None:
    request = wire.EmbedRequest(
        texts=("x",), kind="document", model_id="no-such-model"
    )
    expected = bytes.fromhex(frames["refusal_unknown_model"]["request_hex"])
    assert wire.encode_request(request).encode() == expected


def test_request_field_order_is_the_oracles(
    frames: dict[str, dict[str, str]]
) -> None:
    """``embed`` writes kind, runtime, model_id; ``score`` writes model_id first."""
    embed = wire.encode_request(
        wire.EmbedRequest(texts=("t",), model_id="m", runtime="ort")
    )
    assert embed == '{"v":1,"op":"embed","kind":"document","runtime":"ort","model_id":"m","texts":["t"]}'
    score = wire.encode_request(
        wire.ScoreRequest(query="q", documents=("d",), model_id="m", runtime="ort")
    )
    assert score == '{"v":1,"op":"score","model_id":"m","runtime":"ort","query":"q","documents":["d"]}'


# ---------------------------------------------------------------------------
# escaping (port of commands::json_str)
# ---------------------------------------------------------------------------


def test_json_str_escapes_every_control_case() -> None:
    assert wire.json_str('a"b') == '"a\\"b"'
    assert wire.json_str("a\\b") == '"a\\\\b"'
    assert wire.json_str("a\nb\tc\rd") == '"a\\nb\\tc\\rd"'
    assert wire.json_str("\x01") == '"\\u0001"'
    # Backspace and form-feed are the two that json.dumps spells differently
    # (\b, \f); the oracle writes \u00XX and so must we.
    assert wire.json_str("\x08\x0c") == '"\\u0008\\u000c"'
    # DEL and non-ASCII pass through raw (valid JSON, smaller output).
    assert wire.json_str("héllo→\x7f") == '"héllo→\x7f"'


def test_json_str_rejects_nothing_but_quotes_everything() -> None:
    """Emoji and astral-plane characters survive as UTF-8, not surrogate pairs."""
    text = "target 🎯"
    assert wire.json_str(text) == f'"{text}"'
    assert wire.json_str(text).encode("utf-8").decode("utf-8") == f'"{text}"'


def test_embed_request_refuses_bad_input_before_the_socket() -> None:
    with pytest.raises(wire.WireError, match="kind"):
        wire.encode_request(
            wire.EmbedRequest(texts=("t",), kind=cast(wire.EmbedKind, "doc"))
        )
    with pytest.raises(wire.WireError, match="too many texts"):
        wire.encode_request(wire.EmbedRequest(texts=("t",) * (wire.MAX_TEXTS + 1)))


# ---------------------------------------------------------------------------
# framing
# ---------------------------------------------------------------------------


def test_frame_prefix_is_big_endian_length() -> None:
    body = b'{"v":1,"op":"ping"}'
    framed = wire.frame(body)
    assert framed[:4] == struct.pack(">I", len(body))
    assert framed[4:] == body


def test_frame_refuses_empty_and_oversized() -> None:
    with pytest.raises(wire.WireError, match="empty frame"):
        wire.frame(b"")
    with pytest.raises(wire.WireError, match="too large"):
        wire.frame(b"x" * (wire.MAX_FRAME + 1))


def test_read_frame_round_trips_one_frame() -> None:
    framed = wire.encode_frame(wire.PingRequest())
    assert wire.read_frame(FakeStream(framed)) == b'{"v":1,"op":"ping"}'


def test_read_frame_eof_before_any_byte_is_none() -> None:
    assert wire.read_frame_or_eof(FakeStream(b"")) is None


def test_read_frame_truncated_length_is_an_error() -> None:
    with pytest.raises(wire.WireError, match="truncated frame length"):
        wire.read_frame(FakeStream(b"\x00\x00"))


def test_read_frame_truncated_body_is_an_error() -> None:
    with pytest.raises(wire.WireError, match="truncated frame"):
        wire.read_frame(FakeStream(struct.pack(">I", 10) + b"short"))


def test_read_frame_refuses_zero_length_and_oversized_prefix() -> None:
    with pytest.raises(wire.WireError, match="empty frame"):
        wire.read_frame(FakeStream(struct.pack(">I", 0)))
    with pytest.raises(wire.WireError, match="exceeds limit"):
        wire.read_frame(FakeStream(struct.pack(">I", wire.MAX_FRAME + 1)))


def test_read_frame_accepts_a_split_stream() -> None:
    """A short read is normal on a socket; the loop must keep reading."""

    class Dribble:
        def __init__(self, data: bytes) -> None:
            self.data = data
            self.offset = 0

        def recv(self, size: int, /) -> bytes:
            piece = self.data[self.offset : self.offset + min(size, 1)]
            self.offset += len(piece)
            return piece

    framed = wire.encode_frame(wire.StatsRequest())
    assert wire.read_frame(Dribble(framed)) == b'{"v":1,"op":"stats"}'


# ---------------------------------------------------------------------------
# replies
# ---------------------------------------------------------------------------


def test_ping_reply_decodes_servable_and_residents(
    frames: dict[str, dict[str, str]]
) -> None:
    reply = wire.decode_response(bytes.fromhex(frames["search_ping"]["response_hex"]))
    assert isinstance(reply, wire.PingReply)
    assert reply.version == "0.9.1"
    assert reply.dim > 0
    labels = reply.servable_labels()
    assert any(label.startswith("f2llm") for label in labels), labels
    assert any(row.runtime == "ort" for row in reply.servable)
    # `can_serve` is the question a caller actually asks; an id in the list is
    # servable, and an unknown id is not.
    assert reply.can_serve(F2LLM_ID, "ort")
    assert not reply.can_serve("no-such-model", "ort")


def test_ping_pre_servable_daemon_falls_back_to_strict_equality() -> None:
    """An older daemon sends one model and no list; the strict rule is true."""
    body = b'{"version":"0.8.0","model_id":"stub-256","pid":1,"uptime_s":0,"dim":256}'
    reply = wire.decode_response(body)
    assert isinstance(reply, wire.PingReply)
    assert reply.servable == ()
    assert reply.residents == ()
    assert reply.can_serve("stub-256")
    assert not reply.can_serve("f2llm-whatever")


def test_embed_reply_carries_vectors_dim_and_zero_truncated(
    frames: dict[str, dict[str, str]]
) -> None:
    reply = wire.decode_response(bytes.fromhex(frames["search_embed"]["response_hex"]))
    assert isinstance(reply, wire.EmbedReply)
    assert reply.dim == 256
    assert len(reply.vectors) == 1
    assert len(reply.vectors[0]) == 256
    assert reply.truncated == 0


def test_stats_reply_decodes_residents(frames: dict[str, dict[str, str]]) -> None:
    reply = wire.decode_response(bytes.fromhex(frames["status_stats"]["response_hex"]))
    assert isinstance(reply, wire.StatsReply)
    assert reply.pid > 0
    assert reply.requests_served >= 0
    assert all(row.kind in ("embedder", "scorer") for row in reply.residents)


def test_score_and_shutdown_shapes_decode() -> None:
    score = wire.decode_response(b'{"scores":[1.5,-2.25],"truncated":1}')
    assert isinstance(score, wire.ScoreReply)
    assert score.scores == (1.5, -2.25)
    assert score.truncated == 1
    # Absent `truncated` is 0: the field is additive, never a protocol bump.
    assert wire.decode_response(b'{"scores":[0.0]}') == wire.ScoreReply(scores=(0.0,))
    stopped = wire.decode_response(b'{"ok":true}')
    assert isinstance(stopped, wire.ShutdownReply)
    assert stopped.ok is True


def test_error_reply_reads_permanence_out_of_the_hint(
    frames: dict[str, dict[str, str]]
) -> None:
    """There is no status code: `hint` IS the contract (worker.rs, score.rs).

    A busy refusal is checked first and is fallback-eligible; the two transient
    hints the worker emits follow; everything else is permanent, including a
    caller bug for which retrying cannot help either.
    """
    permanent = wire.decode_response(
        bytes.fromhex(frames["refusal_unknown_model"]["response_hex"])
    )
    assert isinstance(permanent, wire.ErrorReply)
    assert permanent.kind == "permanent"
    assert permanent.hint.startswith("ask for a model this build can hold")

    busy = wire.ErrorReply(
        "embed queue is full (32 pending pages) — this daemon is saturated, not broken",
        "the client falls back in-process for this page; retry later or run with --no-daemon",
    )
    assert busy.kind == "busy"
    assert busy.is_busy and not busy.is_permanent

    transient = wire.ErrorReply(
        "load embedder `f2llm-80m-q8` on ort: ...",
        wire.TRANSIENT_EMBED_HINT,
    )
    assert transient.kind == "transient"
    assert wire.ErrorReply("boom", wire.TRANSIENT_SCORE_HINT).kind == "transient"
    # A malformed request is nobody's transient: retrying it cannot help.
    assert wire.ErrorReply("embed request with no texts", "send at least one text").kind == (
        "permanent"
    )


def test_decoder_drops_malformed_rows_instead_of_failing() -> None:
    body = (
        b'{"version":"0.9.1","model_id":"stub-256","pid":1,"uptime_s":2,"dim":256,'
        b'"servable":[{"dim":256,"runtime":"ort"},{"model_id":"stub-256","dim":256}],'
        b'"residents":[{"model_id":"x"},{"model":"stub","kind":"weird",'
        b'"model_id":"stub-256","idle_s":3}]}'
    )
    reply = wire.decode_response(body)
    assert isinstance(reply, wire.PingReply)
    # A servable row without a model_id is dropped; a resident without a name is
    # dropped; an unfamiliar kind is kept as `resident`.
    assert tuple(row.model_id for row in reply.servable) == ("stub-256",)
    assert len(reply.residents) == 1
    assert reply.residents[0].kind == "resident"
    assert reply.residents[0].runtime == "ort"


def test_decoder_rejects_a_non_object_and_an_unknown_shape() -> None:
    with pytest.raises(wire.WireError, match="must be a JSON object"):
        wire.decode_response(b"[1,2]")
    with pytest.raises(wire.WireError, match="unrecognised response object"):
        wire.decode_response(b'{"hello":"world"}')
    with pytest.raises(wire.WireError, match="not UTF-8"):
        wire.decode_response(b"\xff\xfe")


def test_embed_reply_requires_dim() -> None:
    with pytest.raises(wire.WireError, match="no numeric 'dim'"):
        wire.decode_response(b'{"vectors":[[1.0]]}')


def test_embed_reply_refuses_a_non_numeric_component() -> None:
    with pytest.raises(wire.WireError, match=r"vectors\[0\]\[0\] must be a number"):
        wire.decode_response(b'{"vectors":[["x"]],"dim":1}')


def test_vector_bits_survive_the_decimal_round_trip(
    fixture_doc: dict[str, Any],
) -> None:
    """The wire writes the shortest decimal that round-trips an f32.

    So an f64 decode followed by one cast to f32 restores the exact bits the
    daemon sent — the property the round-trip gate rests on. Checked against the
    in-process vector the same binary produced for the same text.
    """
    inproc = fixture_doc["inproc"]
    raw = __import__("base64").b64decode(str(inproc["vec_b64"]))
    dim = int(str(inproc["dim"]))
    assert len(raw) == dim * 4
    expected: Sequence[float] = struct.unpack(f"<{dim}f", raw)
    reply = wire.decode_response(
        bytes.fromhex(fixture_doc["frames"]["index_embed"]["response_hex"])
    )
    assert isinstance(reply, wire.EmbedReply)
    got = reply.vectors[0]
    assert len(got) == dim
    for mine, want in zip(got, expected):
        assert struct.pack("<f", mine) == struct.pack("<f", want)
    # And the f64 values themselves differ only by the decimal rounding.
    assert max(abs(a - b) for a, b in zip(got, expected)) < 1e-7
