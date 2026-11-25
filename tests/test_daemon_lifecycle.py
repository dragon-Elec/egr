"""Connection lifecycle for the daemon client (pyegr.daemon).

Two tiers, like the other parity tests:

* hermetic — socket-path precedence, the absent-daemon error, one connection per
  request, the refusal classification, and the deadline, all against a purpose-
  built fake daemon or no daemon at all;
* live — the real daemon on ``/run/user/<uid>/egr/daemon.sock`` (skipped when
  nothing listens): ping reports servable models and residents, and an Embed
  returns the exact f32 bits the in-process Rust embedder produced for the same
  text (``tests/fixtures/wire/frames.json``'s ``inproc`` section, captured with
  ``egr index --no-deremon`` — see ``tools/capture_wire_frames.py``).
"""

import json
import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Iterator

import pytest

from pyegr import wire
from pyegr.daemon import (
    Daemon,
    DaemonProtocol,
    DaemonRefused,
    DaemonTimeout,
    DaemonUnavailable,
    embed_timeout,
    resolve_socket,
    tmp_dir,
)
from pyegr.stub_embedder import embed_text

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wire" / "frames.json"
F2LLM_ID = "f2llm-80m-q8:0353bb5e2d78444a:ce977380530921bc"


@pytest.fixture(scope="module")
def fixture_doc() -> dict:
    return json.loads(FIXTURE.read_text())


# ---------------------------------------------------------------------------
# a fake daemon: the bytes a real one sends, without a model
# ---------------------------------------------------------------------------


class FakeDaemon:
    """One listener, one reply per request, accept count recorded."""

    def __init__(self, path: Path, replies: list[bytes]) -> None:
        self.path = path
        self.replies = replies
        self.connections = 0
        self.requests: list[bytes] = []
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(path))
        self._listener.listen(8)
        self._listener.settimeout(0.05)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "FakeDaemon":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._listener.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with conn:
                self.connections += 1
                body = wire.read_frame(conn)
                self.requests.append(body)
                reply = self.replies[min(self.connections - 1, len(self.replies) - 1)]
                conn.sendall(struct.pack(">I", len(reply)) + reply)

    def wait_for(self, count: int, timeout: float = 2.0) -> None:
        deadline = time.monotonic() + timeout
        while self.connections < count and time.monotonic() < deadline:
            time.sleep(0.01)


@pytest.fixture()
def ping_reply(fixture_doc: dict) -> bytes:
    return bytes.fromhex(fixture_doc["frames"]["search_ping"]["response_hex"])


# ---------------------------------------------------------------------------
# socket resolution (daemon::socket::resolve precedence)
# ---------------------------------------------------------------------------


def test_explicit_path_wins_over_every_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_SOCKET", "/tmp/from-env.sock")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1234")
    assert resolve_socket("/tmp/explicit.sock") == Path("/tmp/explicit.sock")


def test_egr_socket_wins_over_xdg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EGR_SOCKET", "/tmp/from-env.sock")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1234")
    assert resolve_socket() == Path("/tmp/from-env.sock")


def test_xdg_runtime_dir_is_second(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGR_SOCKET", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1234")
    assert resolve_socket() == Path("/run/user/1234/egr/daemon.sock")


def test_tmp_fallback_is_per_uid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EGR_SOCKET", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    assert resolve_socket() == tmp_dir() / "daemon.sock"
    assert str(tmp_dir()) == f"/tmp/egr-{os.geteuid()}"


def test_resolution_creates_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A read must not create state: the client never mkdirs the socket dir."""
    monkeypatch.delenv("EGR_SOCKET", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    resolved = resolve_socket()
    assert resolved == tmp_path / "egr" / "daemon.sock"
    assert not (tmp_path / "egr").exists()


# ---------------------------------------------------------------------------
# absent daemon / deadline / refusal
# ---------------------------------------------------------------------------


def test_absent_daemon_names_the_socket_and_the_remedy(tmp_path: Path) -> None:
    missing = tmp_path / "nothing.sock"
    with pytest.raises(DaemonUnavailable) as caught:
        Daemon(missing).ping()
    error = caught.value
    assert str(missing) in error.message
    assert "egr serve" in error.hint
    # It is a CommandError (exit 1), never a usage error: the invocation is fine.
    assert error.exit_code == 1


def test_missing_directory_is_absence_not_a_crash(tmp_path: Path) -> None:
    with pytest.raises(DaemonUnavailable):
        Daemon(tmp_path / "no" / "such" / "dir" / "daemon.sock").ping()


def test_deadline_expires_as_a_timeout_not_an_absence(tmp_path: Path) -> None:
    """A daemon that accepted but did not answer is alive, not absent."""
    path = tmp_path / "mute.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    listener.listen(1)
    stop = threading.Event()

    def hold() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(65536)  # read the request, never reply
            stop.wait(2.0)
        finally:
            conn.close()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        with pytest.raises(DaemonTimeout):
            Daemon(path, timeout=0.1).ping()
    finally:
        stop.set()
        thread.join(timeout=5)
        listener.close()


def test_refusal_raises_with_the_permanence_it_carries(
    tmp_path: Path, fixture_doc: dict
) -> None:
    refusal = bytes.fromhex(fixture_doc["frames"]["refusal_unknown_model"]["response_hex"])
    with FakeDaemon(tmp_path / "d.sock", [refusal]) as fake:
        with pytest.raises(DaemonRefused) as caught:
            Daemon(fake.path).embed(("x",), model_id="no-such-model")
    assert caught.value.is_permanent
    assert "no embedder in this build matches" in caught.value.message
    assert "ask for a model this build can hold" in caught.value.hint


def test_busy_refusal_is_flagged_busy(tmp_path: Path) -> None:
    busy = (
        b'{"error":{"message":"embed queue is full (32 pending pages) \xe2\x80\x94 this '
        b'daemon is saturated, not broken","hint":"the client falls back in-process '
        b'for this page; retry later or run with --no-daemon"}}'
    )
    with FakeDaemon(tmp_path / "d.sock", [busy]) as fake:
        with pytest.raises(DaemonRefused) as caught:
            Daemon(fake.path).embed(("x",), model_id="stub-256")
    assert caught.value.is_busy
    assert not caught.value.is_permanent


# ---------------------------------------------------------------------------
# one request per connection
# ---------------------------------------------------------------------------


def test_each_request_opens_and_closes_its_own_connection(
    tmp_path: Path, ping_reply: bytes
) -> None:
    with FakeDaemon(tmp_path / "d.sock", [ping_reply]) as fake:
        daemon = Daemon(fake.path)
        daemon.ping()
        fake.wait_for(1)
        daemon.ping()
        fake.wait_for(2)
    assert fake.connections == 2
    assert fake.requests == [b'{"v":1,"op":"ping"}', b'{"v":1,"op":"ping"}']


def test_ping_probe_answers_what_the_daemon_can_load(
    tmp_path: Path, fixture_doc: dict
) -> None:
    reply = bytes.fromhex(fixture_doc["frames"]["search_ping"]["response_hex"])
    with FakeDaemon(tmp_path / "d.sock", [reply]) as fake:
        ping = Daemon(fake.path).probe()
    assert ping.can_serve(F2LLM_ID, "ort")
    assert not ping.can_serve(F2LLM_ID, "burn") or any(
        row.runtime == "burn" for row in ping.servable
    )


def test_unexpected_reply_shape_is_a_protocol_error(tmp_path: Path) -> None:
    with FakeDaemon(tmp_path / "d.sock", [b'{"scores":[1.0]}']) as fake:
        with pytest.raises(DaemonProtocol):
            Daemon(fake.path).ping()


def test_embed_timeout_scales_with_payload_and_honours_the_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EGR_TEST_EMBED_TIMEOUT_MS", raising=False)
    assert embed_timeout(["short"]) == 30.0
    # 480 tok/s at bytes/3: 480 * 3 * 61 = 87,840 bytes is ~61 s of allowance.
    assert embed_timeout(["x" * 87_840]) > 30.0
    monkeypatch.setenv("EGR_TEST_EMBED_TIMEOUT_MS", "250")
    assert embed_timeout(["x" * 100_000]) == 0.25


# ---------------------------------------------------------------------------
# live daemon — skipped when nothing listens
# ---------------------------------------------------------------------------

LIVE = resolve_socket()


def _live_ping() -> wire.PingReply | None:
    if not LIVE.is_socket():
        return None
    try:
        return Daemon(LIVE).ping()
    except Exception:
        return None


LIVE_PING = _live_ping()

live_only = pytest.mark.skipif(
    LIVE_PING is None,
    reason=f"no daemon listening at {LIVE}",
)
needs_f2llm = pytest.mark.skipif(
    LIVE_PING is None or not LIVE_PING.can_serve(F2LLM_ID, "ort"),
    reason=f"daemon at {LIVE} cannot serve {F2LLM_ID} on ort",
)
needs_stub = pytest.mark.skipif(
    LIVE_PING is None or not LIVE_PING.can_serve("stub-256", "ort"),
    reason=f"daemon at {LIVE} does not serve the stub",
)


@live_only
def test_live_ping_reports_servable_models_and_residents() -> None:
    ping = Daemon(LIVE).probe()
    assert ping.version, "a ping without a version is not a real daemon"
    assert ping.dim > 0
    # `servable` is what the daemon could load; `residents` what it holds now.
    # Both are exactly the question a caller must ask before choosing a model.
    assert ping.servable, "a multi-model daemon advertises at least one model"
    assert all(row.dim > 0 and row.runtime in ("ort", "burn") for row in ping.servable)
    assert ping.servable_labels() == [
        f"{row.model_id} ({row.runtime})" for row in ping.servable
    ]


@needs_f2llm
def test_live_embed_matches_the_in_process_rust_vector(fixture_doc: dict) -> None:
    """The round-trip gate: byte-identical f32, not "within a tolerance".

    The fixture's ``inproc`` bytes are what ``egr index --embedder f2llm
    --no-daemon`` wrote into ``chunk_vectors`` for the captured ceremony string.
    The daemon's decimal reply must cast back to those exact bits, which proves
    the client half adds no precision loss on the way back.
    """
    inproc = fixture_doc["inproc"]
    model_id = str(inproc["model_id"])
    expected = struct.unpack(
        f"<{int(inproc['dim'])}f", __import__("base64").b64decode(str(inproc["vec_b64"]))
    )
    reply = Daemon(LIVE).embed(
        (str(inproc["text"]),), model_id=model_id, runtime="ort"
    )
    got = reply.vectors[0]
    assert len(got) == len(expected)
    for mine, want in zip(got, expected):
        assert struct.pack("<f", mine) == struct.pack("<f", want)


@needs_stub
def test_live_stub_embed_matches_the_stub_seed() -> None:
    """The stub needs no weights, so this runs on every daemon."""
    text = "signing key rotation"
    got = Daemon(LIVE).embed((text,), model_id="stub-256", runtime="ort").vectors[0]
    want = embed_text(text)
    assert len(got) == len(want)
    assert all(struct.pack("<f", a) == struct.pack("<f", b) for a, b in zip(got, want))
