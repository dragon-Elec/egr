"""Shared plumbing for the parity suites.

Two fixtures:

* ``stub_index`` — a session-scoped cache of *built* stub indexes. The build is
  deterministic for a given corpus, model and front end, so a dozen tests that
  only need "an index over this tree" were each paying for the same 50-chunk
  build. Build once, hand each test a private copy.
* ``probe_corpus`` — a private copy of ``probe/corpus`` for tests that genuinely
  need a fresh (unindexed) tree.

A cached index stores ABSOLUTE chunk paths, so a copy has to be relocated:
``_relocate`` rewrites ``chunks.path`` and ``files.path`` from the cached root
to the copy's root. ``chunks_fts`` holds only bodies and ``vectors.bin`` holds
no path, so both are copied byte for byte. Every file in the tree keeps its
mtime through ``copytree`` (``copy2``), which is what keeps a stored ``mtime``
in agreement with the live file and every ``stale`` verdict at ``fresh``.

The cache key covers the corpus content, the builder (for the oracle: the
binary's path, size and mtime; for the port: a digest of ``pyegr/``), the extra
argv and a format version. The port digest is load-bearing: without it a code
change would be answered from a stale cache, and this cache would hide exactly
the drift these suites exist to catch.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_ROOT = Path("/tmp/opencode/pytest-index-cache")
#: Bump when the cache layout or the relocation changes.
FORMAT = "v1"
CORPUS = ROOT / "probe" / "corpus"


def binary() -> Path | None:
    """The oracle, by ``$EGR_BIN`` or PATH; ``None`` when it is not installed."""
    exe = os.environ.get("EGR_BIN") or shutil.which("egr")
    return Path(exe) if exe else None


def tree_digest(root: Path) -> str:
    """Content digest of every file under ``root``, path included."""
    digest = hashlib.blake2b(digest_size=16)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.blake2b(path.read_bytes(), digest_size=16).digest())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _port_digest() -> str:
    return tree_digest(ROOT / "pyegr")


def _builder_digest(builder: str) -> str:
    if builder == "port":
        return f"port:{_port_digest()}"
    exe = binary() if builder == "oracle" else Path(builder)
    assert exe is not None, "no oracle binary to build the cached index with"
    stat = exe.stat()
    return f"exe:{exe}:{stat.st_size}:{int(stat.st_mtime)}"


def _relocate(dest: Path, old_root: Path) -> None:
    """Point every stored path at ``dest`` instead of the cached root."""
    db_path = dest / "egr" / "index.db"
    if not db_path.is_file():
        raise AssertionError(f"cached index has no {db_path}")
    prefix = str(old_root)
    db = sqlite3.connect(db_path, isolation_level=None)
    try:
        # The copy is scratch: durability buys nothing and an fsync here cost
        # 0.5-15 s on a loaded box (measured 2026-11-26), the same order as the
        # whole suite. One transaction, no sync.
        db.execute("PRAGMA synchronous=OFF")
        db.execute("BEGIN")
        for table in ("chunks", "files"):
            # substr, not LIKE: a path may contain ``_`` or ``%``.
            rows = db.execute(
                f"select rowid, path from {table} where substr(path,1,?)=?",
                (len(prefix) + 1, prefix + "/"),
            ).fetchall()
            db.executemany(
                f"update {table} set path=? where rowid=?",
                [
                    (str(dest) + str(path)[len(prefix) :], rowid)
                    for rowid, path in rows
                ],
            )
        db.execute("COMMIT")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        db.close()
    for suffix in ("-wal", "-shm"):
        (db_path.with_name(db_path.name + suffix)).unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class CachedIndex:
    """A built tree: the corpus files plus the ``egr/`` beside them."""

    root: Path
    report: dict

    @property
    def model(self) -> str:
        return str(self.report["model"])


class StubIndexCache:
    """Build a stub index once per (corpus, builder, argv) and copy it out."""

    def __init__(self, cache_root: Path) -> None:
        cache_root.mkdir(parents=True, exist_ok=True)
        self._cache = cache_root
        self._built: dict[str, CachedIndex] = {}

    # -- building ----------------------------------------------------------

    def _key(self, corpus: Path, builder: str, extra: tuple[str, ...]) -> str:
        material = "\0".join(
            (FORMAT, _builder_digest(builder), tree_digest(corpus), *extra)
        )
        return hashlib.blake2b(material.encode(), digest_size=12).hexdigest()

    def _build(
        self, key: str, corpus: Path, builder: str, extra: tuple[str, ...]
    ) -> CachedIndex:
        final = self._cache / key
        if (final / "report.json").is_file() and (final / "root" / "egr").is_dir():
            # A previous session built this exact (corpus, builder, argv).
            return CachedIndex(final / "root", json.loads((final / "report.json").read_text()))
        staging = self._cache / f"{key}.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        root = staging / "root"
        shutil.copytree(corpus, root)

        argv = ["index", str(root), "--embedder", "stub", "--json", *extra]
        if builder == "port":
            from tests.clihelpers import run_cli

            done = run_cli(argv)
            assert done.returncode == 0, f"port index failed: {done.stdout}{done.stderr}"
            report = json.loads(done.stdout)
        else:
            exe = binary() if builder == "oracle" else Path(builder)
            assert exe is not None, "no oracle binary to build the cached index"
            proc = subprocess.run(
                [str(exe), *argv],
                capture_output=True,
                text=True,
                timeout=600,
                env={k: v for k, v in os.environ.items() if not k.startswith("EGR_")},
            )
            assert proc.returncode == 0, f"oracle index failed: {proc.stdout}{proc.stderr}"
            report = json.loads(proc.stdout)

        db_path = root / "egr" / "index.db"
        db = sqlite3.connect(db_path, isolation_level=None)
        try:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            db.close()
        for suffix in ("-wal", "-shm"):
            (db_path.with_name(db_path.name + suffix)).unlink(missing_ok=True)

        (staging / "report.json").write_text(json.dumps(report))
        shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
        # The build recorded ``staging/root`` paths; the tree now lives at
        # ``final/root``, so the cached copy has to be repointed before it is
        # handed out (and every later ``copy`` relies on it being right).
        _relocate(final / "root", staging / "root")
        return CachedIndex(
            final / "root", json.loads((final / "report.json").read_text())
        )

    def build(
        self, corpus: Path, *, builder: str = "port", extra: tuple[str, ...] = ()
    ) -> CachedIndex:
        key = self._key(corpus, builder, extra)
        cached = self._built.get(key)
        if cached is None:
            cached = self._build(key, corpus, builder, extra)
            self._built[key] = cached
        return cached

    # -- handing it out ----------------------------------------------------

    def copy(
        self,
        corpus: Path,
        dest: Path,
        *,
        builder: str = "port",
        extra: tuple[str, ...] = (),
    ) -> Path:
        """Copy the cached tree (and its index) to ``dest``, relocated."""
        cached = self.build(corpus, builder=builder, extra=extra)
        shutil.copytree(cached.root, dest, symlinks=True)
        _relocate(dest, cached.root)
        return dest

    def report(
        self, corpus: Path, *, builder: str = "port", extra: tuple[str, ...] = ()
    ) -> dict:
        """What the builder printed when it built the cached index."""
        return self.build(corpus, builder=builder, extra=extra).report


@pytest.fixture(scope="session")
def stub_index(tmp_path_factory: pytest.TempPathFactory) -> StubIndexCache:
    """The session's settled stub indexes; cache survives the run on disk."""
    return StubIndexCache(CACHE_ROOT)


@pytest.fixture()
def probe_corpus(tmp_path: Path) -> Path:
    """A private, unindexed copy of the probe corpus."""
    dest = tmp_path / "corpus"
    shutil.copytree(CORPUS, dest)
    return dest
