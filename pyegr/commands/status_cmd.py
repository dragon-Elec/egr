"""``egr status``: index inventory, the stale-file census and the daemon probe.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). Everything here reads
without a model and without creating ``<root>/egr/`` (constraint 7): the store
layer's ``open_existing`` is the read path, and this module owns only the
presentation of what it returns plus the one ``stats`` socket op.
"""

from __future__ import annotations

import argparse
import os
import socket as _socket
import sqlite3
import struct
from pathlib import Path
from typing import Any, TextIO

from .. import errors, freshness, runtime_gate
from ..errors import CommandError
from ..store import Store, StoreError


def _cmd_status(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    if bool(ns.fleet):
        return _status_fleet(json_mode=json_mode, out=out, err=err)
    return _status_root(
        root, check=bool(ns.check), json_mode=json_mode, quiet=quiet, out=out, err=err
    )


def _status_root(
    root: Path,
    *,
    check: bool,
    json_mode: bool,
    quiet: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    daemon = _daemon_status(_socket_path_from_env(), err=err)
    # `Store.open_existing` is the store lane's read path: it returns None
    # without creating `<root>/egr/` (constraint 7) and owns the schema/meta
    # knowledge, so this command does not re-implement either.
    try:
        store = Store.open_existing(root)
    except (StoreError, sqlite3.Error) as exc:
        raise CommandError(f"open index {root / 'egr' / 'index.db'}: {exc}") from exc
    if store is None:
        document: dict[str, Any] = {
            "root": str(root),
            "indexed": False,
            "daemon": daemon,
        }
        if json_mode:
            out.write(errors.encode_json(document) + "\n")
            return 0
        out.write(f"root: {root}\n")
        out.write("not indexed — run `egr index <path>`\n")
        _print_daemon_human(daemon, out)
        return 0

    with store:
        try:
            model, dim_text = store.stored_backend()
            total = store.count()
            paths = _paths_with_counts(store.db)
            verdict, mismatch = _vectors_verdict(store, dim_text, total)
            # Validated, not coerced: a marker saying ``runtme=burn`` is a
            # corrupt index and the oracle fails on it (store::stored_runtime).
            runtime = runtime_gate.parse_marker(store.get_meta("runtime"))
            stale = _staleness(store.db, err=err) if check else None
        except (StoreError, sqlite3.Error) as exc:
            raise CommandError(f"read index {root}: {exc}") from exc

    if json_mode:
        document = {
            "root": str(root),
            "indexed": True,
            "model": model,
            "dim": _as_int(dim_text),
            # The oracle's key ORDER, runtime immediately after dim
            # (commands/status.rs). ``runtime_recorded: false`` means a
            # pre-marker index, read as ort.
            "runtime": runtime or "ort",
            "runtime_recorded": runtime is not None,
            "chunks": total,
            "paths": len(paths),
            "vectors": verdict,
            "vectors_mismatch": mismatch,
            "daemon": daemon,
        }
        if stale is not None:
            document["stale"] = stale
        out.write(errors.encode_json(document) + "\n")
        return 0

    out.write(f"root: {root}\n")
    out.write(f"model: {model} (dim {dim_text})\n")
    out.write(
        f"runtime: {runtime or 'ort'}"
        + (
            ""
            if runtime is not None
            else " (not recorded — index predates runtime recording, treated as ort)"
        )
        + "\n"
    )
    out.write(f"chunks: {total} across {len(paths)} paths\n")
    if verdict == "missing":
        out.write("vectors: MISSING — rerun `egr index`\n")
    else:
        meta = store.vec_meta()
        if verdict == "consistent":
            out.write(f"vectors: {meta.count} rows x dim {meta.dim} (int8) — consistent\n")
        else:
            out.write(
                f"vectors: {meta.count} rows x dim {meta.dim} — INCONSISTENT with DB "
                f"({total} chunks, model dim {dim_text}): "
                f"{mismatch or 'unknown mismatch'}; rerun `egr index`\n"
            )
    for path, count in paths[:40]:
        out.write(f"  {count:>5}  {path}\n")
    if len(paths) > 40:
        out.write(f"  ... and {len(paths) - 40} more paths\n")
    if stale is not None:
        out.write(
            "stale: {} files — {} fresh, {} changed, {} deleted, {} unknown\n".format(
                stale["files"],
                stale["fresh"],
                stale["changed"],
                stale["deleted"],
                stale["unknown"],
            )
        )
        for row in stale["paths"]:
            out.write(f"  {row['status']:>8}  {row['path']}\n")
    _print_daemon_human(daemon, out)
    return 0


def _status_fleet(*, json_mode: bool, out: TextIO, err: TextIO) -> int:
    sockets = _fleet_sockets()
    entries: list[dict[str, Any] | None] = []
    failures: list[tuple[Path, BaseException]] = []
    for socket_path in sockets:
        info, failure = _probe_daemon(socket_path)
        if info is not None:
            entries.append(_fleet_object(info, socket_path))
        else:
            entries.append(None)
            if failure is not None:
                failures.append((socket_path, failure))

    if json_mode:
        out.write(errors.encode_json({"fleet": entries}) + "\n")
        for socket_path, failure in failures:
            err.write(f"fleet: {socket_path} not answering ({failure}) — left alone\n")
        return 0

    running = [(path, info) for path, info in zip(sockets, entries) if info is not None]
    for socket_path, info in running:
        assert info is not None
        residents = info.get("residents") or []
        out.write(
            f"daemon: {socket_path} (pid {info.get('pid')}, uptime "
            f"{info.get('uptime_s')}s, rss {info.get('rss_mb')} MB, "
            f"{info.get('requests_served')} requests, {len(residents)} resident)\n"
        )
    for socket_path in sockets:
        if socket_path not in [p for p, _ in running]:
            out.write(f"daemon: {socket_path} not answering (left alone)\n")
    if not sockets:
        out.write("no daemons running\n")
    return 0


def _paths_with_counts(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    return [
        (str(path), int(count))
        for path, count in conn.execute(
            "SELECT path, count(*) FROM chunks GROUP BY path ORDER BY path"
        )
    ]


def _vectors_verdict(
    store: Store, db_dim: str, total: int
) -> tuple[str, str | None]:
    """``consistent`` / ``inconsistent`` / ``missing``, plus the reason.

    Mirrors ``commands/status.rs::verdict``: row count AND dim are compared,
    because a stale-width vector file makes every cosine wrong even when the
    counts happen to agree.
    """
    try:
        meta = store.vec_meta()
    except StoreError:
        return "missing", None
    reasons: list[str] = []
    if meta.count != total:
        reasons.append(f"row count {meta.count} != {total} chunks")
    try:
        model_dim: int | None = int(db_dim.strip())
    except ValueError:
        model_dim = None
    if model_dim != meta.dim:
        reasons.append(f"vector dim {meta.dim} != model dim {db_dim}")
    if reasons:
        return "inconsistent", "; ".join(reasons)
    return "consistent", None


def _staleness(conn: sqlite3.Connection, *, err: TextIO) -> dict[str, Any]:
    try:
        rows = conn.execute("SELECT path, mtime, size FROM files ORDER BY path").fetchall()
    except sqlite3.Error as exc:
        raise CommandError(
            f"read the index's files table: {exc}",
            hint="the index database is unreadable; rerun `egr index`",
        ) from exc
    counts = {"fresh": 0, "changed": 0, "deleted": 0, "unknown": 0}
    nonfresh: list[dict[str, str]] = []
    for path, mtime, size in rows:
        verdict, _ = _verdict(str(path), int(mtime), int(size), err=err)
        counts[verdict] += 1
        if verdict != "fresh":
            nonfresh.append({"path": str(path), "status": verdict})
    return {
        "files": len(rows),
        "fresh": counts["fresh"],
        "changed": counts["changed"],
        "deleted": counts["deleted"],
        "unknown": counts["unknown"],
        "paths": nonfresh,
    }


def _verdict(
    path: str, indexed_mtime: int, indexed_size: int, *, err: TextIO | None = None
) -> tuple[str, int]:
    """Freshness for one stored path; ``unknown`` is a first-class answer.

    Thin tuple view over :mod:`pyegr.freshness`, kept because ``status`` counts
    verdicts by position. The one implementation lives there.
    """
    verdict = freshness.freshness_for(
        path, indexed_mtime, indexed_size, err=err
    )
    return verdict.stale, verdict.indexed_mtime


def _as_int(value: str) -> Any:
    try:
        return int(value.strip())
    except ValueError:
        return value


def _socket_path_from_env() -> Path:
    explicit = os.environ.get("EGR_SOCKET")
    if explicit:
        return Path(explicit)
    return _default_socket()


def _default_socket() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "egr" / "daemon.sock"
    return Path(f"/tmp/egr-{os.getuid()}") / "daemon.sock"


def _fleet_sockets() -> list[Path]:
    """Every daemon socket in the scan dirs, sorted and deduped.

    A daemon lives in whichever directory its parent resolved first; the fleet
    scan checks both so a `status --fleet` is not blind to half the box. The
    ``EGR_TEST_FLEET_DIRS`` override is the oracle's own test seam — parity
    tests (and the Rust suite) must be able to point the scan somewhere
    harmless.
    """
    override = os.environ.get("EGR_TEST_FLEET_DIRS")
    dirs: list[Path] = []
    if override is not None and override.strip():
        dirs.extend(Path(part) for part in override.split(":") if part)
    else:
        runtime = os.environ.get("XDG_RUNTIME_DIR")
        if runtime:
            dirs.append(Path(runtime) / "egr")
        dirs.append(Path(f"/tmp/egr-{os.getuid()}"))
    seen: list[Path] = []
    for directory in dirs:
        try:
            candidates = sorted(directory.glob("*.sock"))
        except OSError:
            continue
        for candidate in candidates:
            if candidate not in seen:
                seen.append(candidate)
    return seen


def _daemon_status(socket_path: Path, *, err: TextIO) -> dict[str, Any]:
    info, failure = _probe_daemon(socket_path)
    if info is None:
        if failure is not None:
            err.write(f"daemon: status probe failed ({failure})\n")
        return {
            "running": False,
            "pid": None,
            "uptime_s": None,
            "rss_mb": None,
            "socket": str(socket_path),
        }
    return {
        "running": True,
        "pid": info.get("pid"),
        "uptime_s": info.get("uptime_s"),
        "rss_mb": info.get("rss_mb"),
        "vram_mb": info.get("vram_mb"),
        "vram_peak_mb": info.get("vram_peak_mb"),
        "requests_served": info.get("requests_served"),
        "residents": info.get("residents", []),
        "socket": str(socket_path),
    }


def _fleet_object(info: dict[str, Any], socket_path: Path) -> dict[str, Any]:
    return {
        "running": True,
        "pid": info.get("pid"),
        "uptime_s": info.get("uptime_s"),
        "rss_mb": info.get("rss_mb"),
        "vram_mb": info.get("vram_mb"),
        "vram_peak_mb": info.get("vram_peak_mb"),
        "requests_served": info.get("requests_served"),
        "socket": str(socket_path),
        "residents": info.get("residents", []),
    }


def _probe_daemon(socket_path: Path) -> tuple[dict[str, Any] | None, BaseException | None]:
    """Send one ``stats`` request. ``(info, None)`` or ``(None, reason)``.

    Absence (EACCES included) is ``(None, None)`` — a node that cannot be
    reached is the normal ``running:false`` answer. Anything else is a
    malformed reply and the reason is reported.
    """
    payload = b'{"v":1,"op":"stats"}'
    try:
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as sock:
            sock.settimeout(2.0)
            sock.connect(str(socket_path))
            sock.sendall(struct.pack(">I", len(payload)) + payload)
            header = _read_exact(sock, 4)
            (length,) = struct.unpack(">I", header)
            if length == 0 or length > 64 * 1024 * 1024:
                return None, ValueError(f"declared frame length {length} out of range")
            body = _read_exact(sock, length)
    except (FileNotFoundError, ConnectionRefusedError, PermissionError, NotADirectoryError):
        return None, None
    except OSError as exc:
        return None, exc
    try:
        import json

        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        return None, exc
    if not isinstance(decoded, dict) or "pid" not in decoded:
        return None, ValueError("stats reply is not an object with a pid")
    return decoded, None


def _read_exact(sock: _socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        piece = sock.recv(remaining)
        if not piece:
            raise ConnectionError("connection closed before the full frame")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _print_daemon_human(daemon: dict[str, Any], out: TextIO) -> None:
    if daemon.get("running"):
        out.write(
            f"daemon: running (pid {daemon.get('pid')}, uptime "
            f"{daemon.get('uptime_s')}s, rss {daemon.get('rss_mb')} MB, "
            f"{daemon.get('requests_served')} requests) at {daemon.get('socket')}\n"
        )
    else:
        out.write(f"daemon: not running (socket would be {daemon.get('socket')})\n")
