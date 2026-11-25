"""`index` parity: what the port writes must be what the binary writes.

Two gates, deliberately separate:

* the COMMITTED golden (``tests/fixtures/index_stub_probe.json``) runs without
  the binary, so CI and a bare ``pytest`` still catch a chunker/ceremony/cache
  drift;
* the LIVE gate re-runs both front ends on the same tree and compares the
  artifacts row by row when ``$EGR_BIN`` (or ``egr`` on PATH) is available.

Paths are compared repo-relative: the two runs live in different scratch
directories, and an absolute path in the golden would pin this box's /tmp.
``vectors.bin`` is compared as a whole-file SHA256 — it carries no path, so a
single differing byte anywhere in the header, scales, rowid map or int8 rows
fails the gate.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import shutil
import sqlite3
import struct
import subprocess
import sys
from typing import TYPE_CHECKING, Any, cast

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pyegr import index as index_mod  # noqa: E402
from tests.clihelpers import run_cli  # noqa: E402

if TYPE_CHECKING:
    from tests.conftest import StubIndexCache

REPO = pathlib.Path(__file__).resolve().parents[1]
CORPUS = REPO / "probe" / "corpus"
GOLDEN = REPO / "tests" / "fixtures" / "index_stub_probe.json"


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _cli_env() -> dict[str, str]:
    """No inherited EGR_* knob: every test pins its own inputs."""
    return {k: v for k, v in os.environ.items() if not k.startswith("EGR_")}


def _run_ours(root: pathlib.Path, *extra: str, force: bool = False) -> dict:
    """The port, in process: same argv, same JSON, no spawn."""
    argv = ["index", str(root), "--embedder", "stub", "--json", *extra]
    if force:
        argv.append("--force")
    done = run_cli(argv)
    assert done.returncode == 0, f"stdout={done.stdout}\nstderr={done.stderr}"
    return json.loads(done.stdout)


def _run_theirs(root: pathlib.Path) -> dict:
    exe = _binary()
    assert exe is not None
    out = subprocess.run(
        [exe, "index", str(root), "--embedder", "stub", "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO,
        env=_cli_env(),
    )
    assert out.returncode == 0, f"stdout={out.stdout}\nstderr={out.stderr}"
    return json.loads(out.stdout)


def _artifact(root: pathlib.Path) -> dict[str, object]:
    """The comparable projection of one index, with paths made root-relative."""
    egr = root / "egr"
    db = sqlite3.connect(egr / "index.db")
    try:
        files = [
            {
                "path": str(r[0]).removeprefix(f"{root}/"),
                "size": r[1],
                "hash": r[2],
                "ceremony": r[3],
            }
            for r in db.execute(
                "select path,size,hash,ceremony from files order by path"
            )
        ]
        chunks = [
            {
                "id": r[0],
                "path": str(r[1]).removeprefix(f"{root}/"),
                "start_line": r[2],
                "end_line": r[3],
                "hash": r[4],
                "body": r[5],
            }
            for r in db.execute(
                "select c.id,c.path,c.start_line,c.end_line,c.hash,f.body from chunks c "
                "join chunks_fts f on f.rowid=c.id order by c.id"
            )
        ]
        meta = dict(db.execute("select key,value from meta order by key"))
        mtimes = [
            int(r[0]) for r in db.execute("select distinct mtime from chunks order by mtime")
        ]
        schema = [
            list(r)
            for r in db.execute(
                "select type,name,sql from sqlite_master order by type,name"
            )
        ]
        cache_keys = [
            (r[0], r[1], r[2])
            for r in db.execute(
                "select key,model_id,dim from chunk_vectors order by key"
            )
        ]
    finally:
        db.close()
    vec = (egr / "vectors.bin").read_bytes()
    dim, count = struct.unpack("<II", vec[4:12])
    rowids = list(
        struct.unpack(f"<{count}q", vec[28 + dim * 4 : 28 + dim * 4 + count * 8])
    )
    return {
        "files": files,
        "chunks": chunks,
        "meta": meta,
        "mtimes": mtimes,
        "schema": schema,
        "cache_keys": cache_keys,
        "dim": dim,
        "count": count,
        "rowids": rowids,
        "vectors_sha256": hashlib.sha256(vec).hexdigest(),
        "vectors_bytes": len(vec),
    }


@pytest.fixture()
def tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A scratch copy of the probe corpus (never index the repo itself)."""
    dest = tmp_path / "corpus"
    shutil.copytree(CORPUS, dest)
    return dest


@pytest.fixture()
def indexed(
    tmp_path: pathlib.Path, stub_index: StubIndexCache
) -> tuple[pathlib.Path, dict]:
    """The corpus with the port's stub index already in it, plus its report.

    Built once per session and copied: ``test_stub_index_matches_the_committed_
    golden`` compares the copy against the committed bytes, so a cache that had
    drifted from a real build fails that gate rather than passing silently.
    """
    dest = tmp_path / "corpus"
    stub_index.copy(CORPUS, dest)
    return dest, stub_index.report(CORPUS)


def test_stub_index_matches_the_committed_golden(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """The gate that runs without the binary.

    Everything in the golden is path-independent: relative paths, chunk bodies
    and hashes, the meta rows, the rowid map and a whole-file digest of
    ``vectors.bin``. A chunker, ceremony, quantizer or cache-key drift moves at
    least one of them.
    """
    tree, report = indexed
    assert report["files_seen"] == 42
    assert report["files_updated"] == 42
    assert report["chunks"] == 50
    assert report["cache_misses"] == 50
    assert report["cache_hits"] == 0
    assert report["embed_calls"] == 1
    assert report["truncated"] == 0
    assert report["model"] == "stub-256"

    got = _artifact(tree)
    golden = json.loads(GOLDEN.read_text())
    assert got["files"] == golden["files"], "files rows drifted"
    assert got["chunks"] == golden["chunks"], "chunk rows drifted"
    assert got["meta"] == golden["meta"], "meta rows drifted"
    assert got["dim"] == golden["dim"] and got["count"] == golden["count"]
    assert got["rowids"] == golden["rowids"], "EGR2 rowid map drifted"
    assert got["vectors_bytes"] == golden["vectors_bytes"]
    assert got["vectors_sha256"] == golden["vectors_sha256"], (
        "vectors.bin is not byte-identical to the oracle's"
    )
    assert got["schema"] == golden["schema"], ".schema drifted"


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
def test_stub_index_matches_the_oracle_live(
    tree: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Both front ends on the same tree; every stored row and every byte."""
    theirs_root = tmp_path / "oracle" / "corpus"
    ours_root = tmp_path / "port" / "corpus"
    theirs_root.parent.mkdir(parents=True)
    ours_root.parent.mkdir(parents=True)
    shutil.copytree(tree, theirs_root)
    shutil.copytree(tree, ours_root)

    theirs = _run_theirs(theirs_root)
    ours = _run_ours(ours_root)

    assert list(ours) == list(theirs), "JSON key order drifted"
    for key in ("files_seen", "files_updated", "files_unchanged", "chunks", "model",
                "pruned", "cache_hits", "cache_misses", "cache_pruned", "embed_calls",
                "truncated", "skipped"):
        assert ours[key] == theirs[key], f"{key}: {ours[key]!r} != {theirs[key]!r}"

    a = _artifact(theirs_root)
    b = _artifact(ours_root)
    for key in ("files", "chunks", "meta", "mtimes", "schema", "cache_keys", "dim",
                "count", "rowids", "vectors_sha256", "vectors_bytes"):
        assert b[key] == a[key], f"{key} drifted from the oracle"


def test_incremental_rerun_embeds_nothing(indexed: tuple[pathlib.Path, dict]) -> None:
    """A warm tree: every file unchanged, every chunk a cache hit, zero embeds."""
    tree, first = indexed
    assert first["files_updated"] == 42

    again = _run_ours(tree)
    assert again["files_seen"] == again["files_unchanged"] == 42
    assert again["files_updated"] == 0
    assert again["chunks"] == first["chunks"] == 50
    assert again["cache_hits"] == 50
    assert again["cache_misses"] == 0
    assert again["embed_calls"] == 0
    assert again["pruned"] == 0

    if (exe := _binary()) is None:
        return
    out = subprocess.run(
        [exe, "index", str(tree), "--embedder", "stub", "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO,
        env=_cli_env(),
    )
    assert out.returncode == 0, out.stderr
    theirs = json.loads(out.stdout)
    # The oracle reading a Python-written index must agree about it.
    assert theirs["files_unchanged"] == theirs["files_seen"] == 42
    assert theirs["chunks"] == 50
    assert theirs["cache_misses"] == 0


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
def test_the_binary_searches_a_python_written_index(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """The swap gate, the schema and every byte it reads came from the port."""
    tree, _ = indexed
    exe = _binary()
    assert exe is not None
    out = subprocess.run(
        [
            exe,
            "--embedder",
            "stub",
            "search",
            "EGR2 calibration scales",
            "--root",
            str(tree),
            "--json",
            "--k",
            "3",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO,
        env=_cli_env(),
    )
    assert out.returncode == 0, f"stdout={out.stdout}\nstderr={out.stderr}"
    payload = json.loads(out.stdout)
    assert payload["results"], "the oracle found nothing in a Python-written index"
    first = payload["results"][0]
    assert first["path"].startswith(str(tree))
    assert first["stale"] == "fresh"
    assert first["legs"]["vector"] is not None or first["legs"]["lexical"] is not None


def test_force_reclaims_the_park_and_rebuilds(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """The success path: the old bytes are released, the new index is complete."""
    tree, _ = indexed
    report = _run_ours(tree, force=True)
    assert report["files_updated"] == 42
    assert report["chunks"] == 50
    assert not (tree / "egr.force-parked").exists(), "the park must be released"
    assert (tree / "egr" / "index.db").is_file()


def test_force_restores_the_previous_index_when_the_rebuild_fails(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """The defect `--force` used to have: a failed run must not cost the index.

    The failure is injected AFTER the park (the rebuild raises), which is the
    only position where the guard is what saves the user's index. The old
    bytes are compared by content hash, not by existence: a partial rebuild
    could leave a directory that looks fine and holds nothing.
    """
    tree, _ = indexed
    before = _artifact(tree)

    def explode(*args: object, **kwargs: object) -> index_mod.CacheStats:
        raise KeyboardInterrupt

    real = index_mod._rebuild_vectors_cached
    index_mod._rebuild_vectors_cached = cast(Any, explode)
    try:
        with pytest.raises(KeyboardInterrupt):
            index_mod.run(
                target=tree,
                root=tree,
                force=True,
                no_ignore=False,
                backend="stub",
                runtime=None,
                no_daemon=False,
                repo_root=REPO,
                json_mode=True,
                quiet=True,
                out=io.StringIO(),
                err=io.StringIO(),
            )
    finally:
        index_mod._rebuild_vectors_cached = cast(Any, real)

    assert not (tree / "egr.force-parked").exists(), "the park must be consumed"
    after = _artifact(tree)
    assert after["chunks"] == before["chunks"]
    assert after["vectors_sha256"] == before["vectors_sha256"]


def test_doc_title_change_rekeys_without_reembedding(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """`--doc-title` is part of the ceremony digest, so it must re-chunk — and
    only re-chunk: the stub embeds raw bodies, so every text is already cached.

    The oracle then reading that index as fully warm is the proof the digest we
    wrote is the digest it computes (the bug class is a knob that silently does
    nothing, the way `--embedder` did under `quick`).
    """
    tree, _ = indexed
    report = _run_ours(tree, "--doc-title", "parent")
    assert report["files_updated"] == 42
    assert report["files_unchanged"] == 0
    assert report["chunks"] == 50
    assert report["cache_hits"] == 50
    assert report["cache_misses"] == 0
    assert report["embed_calls"] == 0

    exe = _binary()
    if exe is None:
        return
    out = subprocess.run(
        [exe, "index", str(tree), "--embedder", "stub", "--doc-title", "parent",
         "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO,
        env=_cli_env(),
    )
    assert out.returncode == 0, out.stderr
    theirs = json.loads(out.stdout)
    assert theirs["files_unchanged"] == 42
    assert theirs["cache_misses"] == 0


def _daemon_serves(model_prefix: str) -> bool:
    """Whether a live daemon advertises an embedder this test can use."""
    from pyegr.daemon import Daemon, DaemonError

    try:
        ping = Daemon.default().probe()
    except DaemonError:
        return False
    return any(
        row.model_id.startswith(model_prefix) and row.runtime == "ort"
        for row in ping.servable
    )


@pytest.mark.skipif(
    not _daemon_serves("f2llm-80m-q8"),
    reason="needs a live daemon advertising f2llm on ort",
)
def test_force_rebuilds_across_a_model_swap(
    indexed: tuple[pathlib.Path, dict],
) -> None:
    """The park's headline use: the swap gate refuses a different model unless
    the old identity is moved aside first, and the rebuild then stands."""
    tree, _ = indexed
    out = run_cli(
        ["index", str(tree), "--embedder", "f2llm", "--force", "--json"]
    )
    assert out.returncode == 0, f"stdout={out.stdout}\nstderr={out.stderr}"
    report = json.loads(out.stdout)
    assert report["model"].startswith("f2llm-80m-q8:")
    assert report["files_updated"] == 42
    assert report["chunks"] == 50
    assert not (tree / "egr.force-parked").exists()


def test_a_named_file_indexes_into_its_parent(tmp_path: pathlib.Path) -> None:
    """`index <file>` puts `<parent>/egr` there — `<file>/egr` cannot exist."""
    directory = tmp_path / "one"
    directory.mkdir()
    target = directory / "note.txt"
    target.write_text("alpha beta gamma " * 40)
    report = _run_ours(target)
    assert report["root"] == str(directory)
    assert report["files_seen"] == 1
    assert (directory / "egr" / "index.db").is_file()
