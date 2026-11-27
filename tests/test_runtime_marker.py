"""The runtime marker: written by ``index``, authoritative on every open.

Burn f32 and ort int8 vectors are ~0.95 cosine apart and ``model_id`` excludes
the runtime, so ``meta.runtime`` is the only thing that stops one ``vectors.bin``
holding two populations. These tests pin the three behaviours the port must
match in the oracle (``commands/runtime.rs``) without needing a model: a fake
daemon stands in for the resident, and the stub/lexical legs cover the rest.

The gate's own table is unit-tested too, because every refusal here is a message
an agent has to act on.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from pyegr import index_embed, runtime_gate, wire
from pyegr.commands.serve_cmd import wants_daemon
from pyegr.errors import CommandError
from pyegr.store import Store
from tests.clihelpers import run_cli

#: An f2llm identity the fake daemon can advertise without reading 80 MB of
#: weights. It only has to carry the registry prefix (`models/registry`).
MODEL_ID = "f2llm-80m-q8:testhash"
DIM = 8


class _FakeDaemon:
    """A resident on ``burn``: advertises f2llm, answers with fixed vectors."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        #: Every ``(texts, runtime)`` the indexer asked for, in order.
        self.requests: list[tuple[tuple[str, ...], str | None]] = []

    def ensure_running(self, *, idle_s: int = 300) -> None:
        return None

    def probe(self) -> wire.PingReply:
        return wire.PingReply(
            version="test",
            model_id=MODEL_ID,
            pid=1,
            uptime_s=1,
            dim=DIM,
            servable=(wire.ServableModel(MODEL_ID, DIM, "burn"),),
        )

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: str = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> wire.EmbedReply:
        self.requests.append((tuple(texts), runtime))
        rows = tuple(
            tuple(float((i + j) % 7) for j in range(DIM))
            for i in range(len(texts))
        )
        return wire.EmbedReply(vectors=rows, dim=DIM)


@pytest.fixture()
def burn_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, _FakeDaemon]:
    """Index a two-file tree through a fake daemon that serves f2llm on burn."""
    fake = _FakeDaemon(tmp_path / "d.sock")

    class _Factory:
        @classmethod
        def default(cls) -> _FakeDaemon:
            return fake

    monkeypatch.setattr(index_embed, "Daemon", _Factory)
    # The weights branch would hash the real 80 MB artifact and refuse this
    # fabricated id; the daemon's advertisement is the documented source when the
    # model directory is absent (`open_embedder`).
    monkeypatch.setattr(index_embed, "known_model_id", lambda backend: None)

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("alpha lantern\nsecond line\n")
    (tree / "b.txt").write_text("beta beta\n")

    done = run_cli(["--root", str(tree), "index", str(tree), "--embedder", "f2llm", "--json"])
    assert done.returncode == 0, done.stdout + done.stderr
    return tree, fake


def _marker(root: Path) -> str | None:
    store = Store.open_existing(root)
    assert store is not None
    with store:
        return store.get_meta("runtime")


# ---------------------------------------------------------------------------
# (a) the marker equals the seat actually served
# ---------------------------------------------------------------------------


def test_index_records_the_runtime_that_served_it(
    burn_index: tuple[Path, _FakeDaemon],
) -> None:
    tree, fake = burn_index
    assert _marker(tree) == "burn"
    # The marker is a CLAIM about the vectors, so every request the indexer made
    # must have asked for that same runtime — a marker written from the wrong
    # variable is the defect this test exists for.
    assert fake.requests, "the indexer never reached the daemon"
    assert {runtime for _, runtime in fake.requests} == {"burn"}


def test_a_fresh_index_pins_the_cpu_seat_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _FakeDaemon(tmp_path / "d.sock")
    # Advertise ort too, so a pin can be satisfied without changing the story.
    original = fake.probe

    def both() -> wire.PingReply:
        reply = original()
        return wire.PingReply(
            version=reply.version,
            model_id=reply.model_id,
            pid=reply.pid,
            uptime_s=reply.uptime_s,
            dim=reply.dim,
            servable=reply.servable + (wire.ServableModel(MODEL_ID, DIM, "ort"),),
        )

    fake.probe = both  # type: ignore[method-assign]

    class _Factory:
        @classmethod
        def default(cls) -> _FakeDaemon:
            return fake

    monkeypatch.setattr(index_embed, "Daemon", _Factory)
    monkeypatch.setattr(index_embed, "known_model_id", lambda backend: None)

    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.txt").write_text("alpha\n")
    done = run_cli(
        [
            "--root", str(tree), "index", str(tree),
            "--embedder", "f2llm", "--infer-runtime", "ort", "--json",
        ]
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert _marker(tree) == "ort"
    assert {runtime for _, runtime in fake.requests} == {"ort"}


# ---------------------------------------------------------------------------
# (b) a contradicting pin is refused: exit 1, ONE JSON object
# ---------------------------------------------------------------------------


def test_a_contradicting_pin_is_one_json_object(
    burn_index: tuple[Path, _FakeDaemon],
) -> None:
    tree, _ = burn_index
    done = run_cli(
        ["--root", str(tree), "search", "--infer-runtime", "ort", "--json", "alpha"]
    )
    assert done.returncode == 1
    assert len(done.stdout.strip().splitlines()) == 1, done.stdout
    payload = json.loads(done.stdout)["error"]
    assert "'burn'" in payload["message"] and "'ort'" in payload["message"]
    assert "--infer-runtime burn" in payload["hint"]
    assert "--force --infer-runtime ort" in payload["hint"]


# ---------------------------------------------------------------------------
# (c) a legacy index works, reports runtime_recorded: false, still refuses a pin
# ---------------------------------------------------------------------------


def test_a_legacy_index_reads_as_ort_and_refuses_a_pin(
    burn_index: tuple[Path, _FakeDaemon],
) -> None:
    tree, _ = burn_index
    db = sqlite3.connect(tree / "egr" / "index.db")
    with db:
        db.execute("DELETE FROM meta WHERE key='runtime'")
    db.close()

    status = run_cli(["--root", str(tree), "status", "--json"])
    assert status.returncode == 0, status.stdout + status.stderr
    payload = json.loads(status.stdout)
    assert payload["runtime"] == "ort"
    assert payload["runtime_recorded"] is False

    # The lexical leg needs no embedder, so this is a working read of a
    # pre-marker index, not a refusal to open it.
    lexical = run_cli(
        ["--root", str(tree), "search", "--vector-weight", "0", "--json", "alpha"]
    )
    assert lexical.returncode == 0, lexical.stdout + lexical.stderr
    assert json.loads(lexical.stdout)["results"]

    refused = run_cli(
        ["--root", str(tree), "search", "--infer-runtime", "burn", "--json", "alpha"]
    )
    assert refused.returncode == 1
    message = json.loads(refused.stdout)["error"]
    assert "before runtimes were recorded" in message["message"]
    assert "treated as 'ort'" in message["message"]


# ---------------------------------------------------------------------------
# (d) `serve` only as the first positional
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["quick", "how do I serve a file", "."], False),
        (["search", "serve", "--json"], False),
        (["serve"], True),
        (["serve", "--stop"], True),
        (["--root", "/tmp", "serve"], True),
        (["--json", "--quiet", "serve", "--detach"], True),
        (["--check-burn", "vs-ort"], True),
        (["--check-burn=vs-ort"], True),
        (["--", "serve"], False),
    ],
)
def test_wants_daemon_is_the_first_positional(argv: list[str], expected: bool) -> None:
    assert wants_daemon(argv) is expected


# ---------------------------------------------------------------------------
# the gate's table, in one place
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stored", "pinned", "answer"),
    [
        (None, None, "ort"),
        (None, "ort", "ort"),
        ("burn", None, "burn"),
        ("burn", "burn", "burn"),
        ("ort", None, "ort"),
    ],
)
def test_the_gate_answers(stored: str | None, pinned: str | None, answer: str) -> None:
    assert runtime_gate.effective(stored, pinned) == answer


@pytest.mark.parametrize(
    ("stored", "pinned", "needle"),
    [
        ("burn", "ort", "was built with runtime 'burn'"),
        (None, "burn", "before runtimes were recorded"),
        ("brun", None, "not ort or burn"),
        (None, "brun", "is not a runtime"),
    ],
)
def test_the_gate_refuses(stored: str | None, pinned: str | None, needle: str) -> None:
    with pytest.raises(CommandError) as excinfo:
        runtime_gate.effective(stored, pinned)
    assert needle in str(excinfo.value)
