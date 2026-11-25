#!/usr/bin/env python3
"""Capture the Rust client's wire frames through a unix-socket proxy.

The framing gate is byte-for-byte, so the fixture this writes must come from the
real client, not from a re-implementation. This script:

  1. binds a proxy socket,
  2. runs the Rust binary with ``EGR_SOCKET`` pointing at it,
  3. forwards each request to the real daemon and records both directions,
  4. writes ``tests/fixtures/wire/frames.json``.

Usage (from the repo root, with a daemon already listening):

    python3 tools/capture_wire_frames.py --stub-index /tmp/opencode/oracle2/idx

It is a tool, not a test: it needs a live daemon and the Rust binary, and the
ping reply carries a pid and an uptime, which are recorded verbatim and must not
be asserted on.
"""

import argparse
import base64
import json
import os
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

MAX_FRAME = 64 * 1024 * 1024
REPO = Path(__file__).resolve().parent.parent


def recv_exact(conn: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        piece = conn.recv(count - len(buf))
        if not piece:
            raise ConnectionError("peer closed inside a frame")
        buf.extend(piece)
    return bytes(buf)


def read_frame(conn: socket.socket) -> bytes | None:
    header = bytearray()
    while len(header) < 4:
        piece = conn.recv(4 - len(header))
        if not piece:
            return None if not header else _truncated(header)
        header.extend(piece)
    (length,) = struct.unpack(">I", bytes(header))
    if length == 0 or length > MAX_FRAME:
        raise ValueError(f"bad frame length {length}")
    return recv_exact(conn, length)


def _truncated(header: bytearray) -> bytes:
    raise ConnectionError(f"truncated frame length ({len(header)} of 4 bytes)")


class Proxy:
    """One request per connection, forwarded to the real daemon."""

    def __init__(self, path: Path, upstream: Path) -> None:
        self.path = path
        self.upstream = upstream
        self.records: list[dict[str, str]] = []
        self._stop = threading.Event()
        if path.exists():
            path.unlink()
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.bind(str(path))
        self._listener.listen(8)
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "Proxy":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._listener.close()

    def _loop(self) -> None:
        self._listener.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            try:
                self._serve(conn)
            finally:
                conn.close()

    def _serve(self, conn: socket.socket) -> None:
        request = read_frame(conn)
        if request is None:
            return
        text = request.decode("utf-8")
        op = json.loads(text).get("op", "?")
        record = {
            "op": op,
            "request_text": text,
            "request_hex": request.hex(),
        }
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.settimeout(60)
            upstream.connect(str(self.upstream))
            upstream.sendall(struct.pack(">I", len(request)) + request)
            reply = read_frame(upstream)
        if reply is None:
            raise ConnectionError("upstream closed without a reply")
        record["response_text"] = reply.decode("utf-8")
        record["response_hex"] = reply.hex()
        self.records.append(record)
        conn.sendall(struct.pack(">I", len(reply)) + reply)

    def take(self) -> list[dict[str, str]]:
        """Records so far, cleared. Called after each subprocess completes."""
        time.sleep(0.1)
        taken, self.records = self.records, []
        return taken


def run(cmd: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    if proc.returncode != 0:
        sys.stderr.write(f"$ {' '.join(cmd)}\nexit {proc.returncode}\n{proc.stdout}\n")
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return proc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--egr", default="/media/ray/data/maintainance/basic-RE/egr/target/release/egr")
    ap.add_argument("--stub-index", required=True, help="an existing stub-256 index root")
    ap.add_argument(
        "--inproc-index",
        default=None,
        help="an index built with `egr index --embedder f2llm --no-daemon`; its "
        "chunk_vectors row is the in-process Rust vector for the captured text",
    )
    ap.add_argument("--workdir", default="/tmp/opencode/wirecap")
    ap.add_argument("--out", default=str(REPO / "tests" / "fixtures" / "wire" / "frames.json"))
    args = ap.parse_args()

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    proxy_path = work / "proxy.sock"
    real = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")) / "egr" / "daemon.sock"
    if not real.exists():
        raise SystemExit(f"no daemon to forward to at {real}")

    env = dict(os.environ)
    env.pop("ORT_DYLIB_PATH", None)
    env["EGR_SOCKET"] = str(proxy_path)
    env["EGR_QUIET"] = "1"

    frames: dict[str, dict[str, str]] = {}

    with Proxy(proxy_path, real) as proxy:
        # 1. ping + embed(query), from `search` on an existing stub index.
        run(
            [args.egr, "search", "signing key rotation", "--root", args.stub_index,
             "--json", "--embedder", "stub"],
            env,
        )
        for record in proxy.take():
            frames[f"search_{record['op']}"] = record

        # 2. ping + embed(document) for a real model id: a 3-line scratch file,
        #    not a corpus index (this is seconds, not the minutes `index` costs
        #    on a real tree).
        tiny = work / "tiny"
        # A fresh tree every run: an unchanged tree is skipped by the
        # incremental indexer, so no embed frame would be sent at all.
        shutil.rmtree(tiny, ignore_errors=True)
        tiny.mkdir()
        (tiny / "a.txt").write_text("alpha line one\nalpha line two\nalpha line three\n")
        run([args.egr, "index", str(tiny), "--embedder", "f2llm", "--quiet"], env)
        for record in proxy.take():
            key = f"index_{record['op']}"
            frames[key] = record

        # 3. stats, the one read `status` makes.
        run([args.egr, "status", "--root", args.stub_index, "--json"], env)
        for record in proxy.take():
            frames[f"status_{record['op']}"] = record

    # 4. A permanent refusal the Rust client cannot provoke (it attaches only
    #    after ping says the model is servable), so it is hand-sent: the reply
    #    is the fixture, and it is what `ErrorReply.is_permanent` is tested on.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5)
        sock.connect(str(real))
        body = b'{"v":1,"op":"embed","kind":"document","model_id":"no-such-model","texts":["x"]}'
        sock.sendall(struct.pack(">I", len(body)) + body)
        refusal = read_frame(sock)
    assert refusal is not None
    frames["refusal_unknown_model"] = {
        "op": "embed",
        "request_text": body.decode(),
        "request_hex": body.hex(),
        "response_text": refusal.decode(),
        "response_hex": refusal.hex(),
    }

    document = {
        "captured": "2026-11-25",
        "binary": subprocess.run(
            [args.egr, "--version"], capture_output=True, text=True
        ).stdout.strip(),
        "note": (
            "Raw bytes the Rust 0.9.1 client sent through a unix-socket proxy, "
            "plus the replies it received. `request_hex`/`response_hex` are the "
            "FRAME BODIES (the 4-byte big-endian length prefix is not included; "
            "frame() proves that half separately). encode_request() must reproduce "
            "`request_hex` exactly. Ping replies carry a pid and an uptime, which "
            "are recorded verbatim and must not be asserted on."
        ),
        "frames": frames,
    }
    if args.inproc_index:
        # The same text embedded IN THE CLIENT PROCESS by the same binary, so
        # "the daemon's vector reached Python unchanged" is checkable without
        # loading a model at test time. chunk_vectors stores the fp32 bytes the
        # embedder emitted (`cache.rs`: len == dim*4).
        db = sqlite3.connect(Path(args.inproc_index) / "egr" / "index.db")
        rows = db.execute("SELECT vec, dim FROM chunk_vectors").fetchall()
        if len(rows) != 1:
            raise SystemExit(
                f"--inproc-index must hold exactly one chunk_vectors row (got {len(rows)})"
            )
        blob, dim = rows[0]
        model_id = db.execute("SELECT value FROM meta WHERE key='model'").fetchone()[0]
        text = json.loads(frames["index_embed"]["request_text"])["texts"][0]
        if len(blob) != dim * 4:
            raise SystemExit(f"chunk_vectors blob is {len(blob)} bytes, dim {dim}")
        document["inproc"] = {
            "source": f"{args.inproc_index}: egr index --embedder f2llm --no-daemon",
            "model_id": model_id,
            "dim": dim,
            "text": text,
            "vec_b64": base64.b64encode(blob).decode("ascii"),
            "note": (
                "fp32 little-endian bytes the in-process embedder produced for "
                "`text`. A daemon Embed of the same text must cast to these "
                "exact f32 bits."
            ),
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    for name, frame in frames.items():
        print(f"  {name:28s} req {len(frame['request_hex']) // 2:5d} B  "
              f"resp {len(frame['response_hex']) // 2:6d} B")
    if args.inproc_index:
        print(f"  inproc vector: dim {document['inproc']['dim']} model "
              f"{document['inproc']['model_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
