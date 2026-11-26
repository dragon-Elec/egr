"""`--no-daemon`: the one-shot scorer and the local static filter.

The port used to refuse the flag (exit 2, "needs an in-process model"). These
tests pin the capability instead: with no socket anywhere, `quick` still answers
— the potion table gather runs here and the judge runs in an `egr-gpu --oneshot`
child — and a daemon that IS listening is not touched.

Every test drives a FAKE `egr-gpu` (a Python script speaking the same frames),
so the suite needs neither the 179 MB binary nor the hs1 weights. The two things
that are real are the frame codec (`pyegr.wire`) and the child's lifecycle.
"""

from __future__ import annotations

import json
import socket
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from pyegr import potion, stub_embedder, wire
from pyegr.errors import CommandError
from pyegr.oneshot import BIN_ENV, OneshotScorer, resolve_gpu_bin

from tests.clihelpers import run_cli

if TYPE_CHECKING:
    from tests.conftest import StubIndexCache

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "probe" / "corpus"

#: One `Score` frame in, one out — `crates/egr-core/src/daemon/oneshot.rs`'s
#: contract, minus the model. The log line is how a test proves the CHILD ran
#: (and how it learns the pid, to prove the child exited).
CHILD = '''#!/usr/bin/env python3
import json, os, struct, sys
raw = sys.stdin.buffer.read()
n = struct.unpack(">I", raw[:4])[0]
req = json.loads(raw[4:4 + n].decode())
assert req["op"] == "score", req
with open(os.environ["ONESHOT_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"pairs": len(req["documents"]), "pid": os.getpid()}) + "\\n")
scores = [float(len(d)) / 100.0 for d in req["documents"]]
body = json.dumps({"scores": scores, "truncated": 0}).encode()
sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
sys.stdout.buffer.flush()
'''


def _fake_gpu(directory: Path, name: str = "egr-gpu") -> Path:
    binary = directory / name
    binary.write_text(CHILD, encoding="utf-8")
    binary.chmod(0o755)
    return binary


def _fake_hs1(directory: Path) -> Path:
    """An identity anchor: `_hs1_model_id` hashes these files, never loads them."""
    directory.mkdir()
    (directory / "model.onnx").write_text("graph", encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    return directory


def _tree(directory: Path) -> Path:
    directory.mkdir()
    (directory / "a.txt").write_text("needle alpha beta\n", encoding="utf-8")
    (directory / "b.txt").write_text("needle gamma delta\n", encoding="utf-8")
    (directory / "c.txt").write_text("unrelated line\n", encoding="utf-8")
    return directory


class _FakeStatic:
    """The local table's shape: same signature, values from the stub embedder."""

    model_id = "potion-code-16m-v2:fake"
    dim = 256

    def embed(
        self,
        texts: tuple[str, ...] | list[str],
        *,
        kind: str = "document",
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> wire.EmbedReply:
        return wire.EmbedReply(
            vectors=tuple(tuple(stub_embedder.embed_text(t)) for t in texts),
            dim=self.dim,
        )


@pytest.fixture()
def fake_static(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the 16 MB artifact with the stub: the seam is `open`, not the math."""
    monkeypatch.setattr(
        potion.LocalStaticEmbedder,
        "open",
        classmethod(lambda cls, directory=None: _FakeStatic()),
    )


def _quick_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "EGR_GPU_BIN": str(_fake_gpu(tmp_path)),
        "EGR_HS1_DIR": str(_fake_hs1(tmp_path / "hs1")),
        "ONESHOT_LOG": str(tmp_path / "child.log"),
        "EGR_SOCKET": str(tmp_path / "absent.sock"),
        **extra,
    }


# ---------------------------------------------------------------------------
# resolution: EGR_GPU_BIN, then `egr`'s sibling, then a refusal
# ---------------------------------------------------------------------------


def test_the_override_wins_and_is_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = _fake_gpu(tmp_path, "custom-gpu")
    sibling = _fake_gpu(tmp_path)
    monkeypatch.setenv(BIN_ENV, str(override))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_gpu_bin() == override
    assert sibling.exists()  # present and NOT chosen: the override is the answer

    # Strict, unlike Rust's `path_fallback`: this module has no sibling of its
    # own to fall back on, so a typo'd override is a refusal naming the variable.
    monkeypatch.setenv(BIN_ENV, str(tmp_path / "missing"))
    with pytest.raises(CommandError) as raised:
        resolve_gpu_bin()
    assert BIN_ENV in raised.value.message


def test_the_sibling_of_egr_on_path_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BIN_ENV, raising=False)
    egr = tmp_path / "egr"
    egr.write_text("#!/bin/sh\n", encoding="utf-8")
    egr.chmod(0o755)
    expected = _fake_gpu(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_gpu_bin() == expected


def test_a_missing_binary_is_named_with_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(BIN_ENV, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(CommandError) as raised:
        resolve_gpu_bin()
    assert "egr-gpu" in raised.value.message
    assert BIN_ENV in raised.value.hint


# ---------------------------------------------------------------------------
# the child: one request, one reply, then gone
# ---------------------------------------------------------------------------


def test_score_spawns_one_child_per_call_and_leaves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "child.log"
    monkeypatch.setenv(BIN_ENV, str(_fake_gpu(tmp_path)))
    monkeypatch.setenv("ONESHOT_LOG", str(log))
    scorer = OneshotScorer.open("hs-rerank-1", runtime=None)
    first = scorer.score("q", ["aaaa", "aa"], model_id="hs-rerank-1:1:2")
    second = scorer.score("q", ["aaa"], model_id="hs-rerank-1:1:2")
    assert first.scores == (4 / 100.0, 2 / 100.0)
    assert second.scores == (3 / 100.0,)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["pairs"] for row in rows] == [2, 1]
    # The child is reaped, not orphaned: `subprocess.run` waits for it, and the
    # gate ("no egr-gpu process left behind") is exactly this assertion.
    assert not any(Path(f"/proc/{row['pid']}").exists() for row in rows)


def test_a_child_that_dies_without_a_reply_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = tmp_path / "egr-gpu"
    dead.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    dead.chmod(0o755)
    monkeypatch.setenv(BIN_ENV, str(dead))
    scorer = OneshotScorer.open("hs-rerank-1")
    with pytest.raises(CommandError) as raised:
        scorer.score("q", ["x"], model_id="hs-rerank-1:1:2")
    assert "exited 3 without a reply frame" in raised.value.message


# ---------------------------------------------------------------------------
# `quick --no-daemon` end to end
# ---------------------------------------------------------------------------


def test_quick_no_daemon_answers_with_no_daemon(
    tmp_path: Path, fake_static: None
) -> None:
    """The capability the flag used to refuse: exit 0, one envelope, no socket."""
    tree = _tree(tmp_path / "tree")
    result = run_cli(
        ["quick", "needle", str(tree), "--no-daemon", "--json", "--k", "2"],
        env_extra=_quick_env(tmp_path),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    # `judge` carries the ARTIFACT identity, as the oracle emits it.
    assert payload["judge"].startswith("hs-rerank-1:")
    assert payload["mode"] == "static+rerank"
    assert payload["timings_ms"]["via_daemon"] is False
    assert payload["timings_ms"]["daemon"] == 0
    # One judge call for the whole candidate set: one child.
    rows = (tmp_path / "child.log").read_text().splitlines()
    assert len(rows) == 1
    assert "one-shot child" in result.stderr


def test_quick_no_daemon_does_not_touch_a_listening_daemon(
    tmp_path: Path, fake_static: None
) -> None:
    """A warm daemon must be ignored, not attached to.

    The listener accepts and closes without answering: it is ALIVE (so a client
    would find it) and useless (so attaching fails loudly). Without the flag the
    run must fail and must have connected; with it, exit 0 and zero connections.
    """
    tree = _tree(tmp_path / "tree")
    sock_path = tmp_path / "live.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(8)
    connections: list[int] = []
    stop = threading.Event()

    def serve() -> None:
        listener.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except (TimeoutError, OSError):
                continue
            connections.append(1)
            conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        env = _quick_env(tmp_path, EGR_SOCKET=str(sock_path))
        mine = run_cli(
            ["quick", "needle", str(tree), "--no-daemon", "--json"], env_extra=env
        )
        assert mine.returncode == 0, mine.stdout + mine.stderr
        assert connections == [], "the child must be used, not the socket"
        assert json.loads(mine.stdout)["timings_ms"]["via_daemon"] is False

        # Control: the same socket IS reachable, so the zero above is a choice.
        theirs = run_cli(["quick", "needle", str(tree), "--json"], env_extra=env)
        assert theirs.returncode == 1, theirs.stdout
        assert len(connections) == 1
    finally:
        stop.set()
        thread.join(timeout=2)
        listener.close()


def test_a_bad_override_refuses_quick_by_name(tmp_path: Path) -> None:
    """Gate: EGR_GPU_BIN=/nonexistent is exit 1, one envelope, the variable named.

    Deliberately BEFORE the static leg: with no child there is no judge at all,
    so the run must not spend 16 MB of table load first.
    """
    tree = _tree(tmp_path / "tree")
    result = run_cli(
        ["quick", "needle", str(tree), "--no-daemon", "--json"],
        env_extra={"EGR_GPU_BIN": "/nonexistent/egr-gpu"},
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert "EGR_GPU_BIN" in payload["error"]["message"]
    assert "not a file" in payload["error"]["message"]


def test_judge_embedder_under_no_daemon_is_a_usage_error(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "tree")
    result = run_cli(
        ["quick", "needle", str(tree), "--no-daemon", "--judge", "embedder", "--json"],
        env_extra=_quick_env(tmp_path),
    )
    assert result.returncode == 2
    message = json.loads(result.stdout)["error"]["message"]
    assert "Score only" in message
    assert "in-process embedder" in message


# ---------------------------------------------------------------------------
# the verbs that still cannot honour it, by name
# ---------------------------------------------------------------------------


def test_index_refuses_no_daemon_naming_the_one_shot_limit(tmp_path: Path) -> None:
    tree = _tree(tmp_path / "tree")
    result = run_cli(["index", str(tree), "--no-daemon", "--json"])
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert "Score only" in payload["error"]["hint"]
    assert not (tree / "egr").exists(), "a refusal must not create state"


def test_search_without_a_daemon_is_not_a_usage_error(tmp_path: Path) -> None:
    """`--no-daemon` is accepted now; the refusal that remains is "not indexed"."""
    tree = _tree(tmp_path / "tree")
    result = run_cli(
        ["search", "needle", "--root", str(tree), "--no-daemon", "--json"]
    )
    assert result.returncode == 1
    assert "not indexed" in json.loads(result.stdout)["error"]["message"]


def test_search_no_daemon_stub_index_never_opens_the_socket(
    tmp_path: Path, stub_index: StubIndexCache
) -> None:
    """A stub index embeds the query locally, so no socket is needed at all.

    This is `search --no-daemon`'s whole honest surface: the stub ceremony is
    identity and `pyegr.stub_embedder` is the same function the indexer used,
    which the committed search golden already gates. A real model needs ort, so
    there the flag refuses by name (`test_index_refuses_no_daemon_...`).
    """
    root = stub_index.copy(CORPUS, tmp_path / "indexed")
    result = run_cli(
        [
            "search",
            "needle",
            "--root",
            str(root),
            "--no-daemon",
            "--embedder",
            "stub",
            "--json",
            "--k",
            "3",
        ],
        env_extra={"EGR_SOCKET": str(tmp_path / "absent.sock")},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["timings_ms"]["via_daemon"] is False
