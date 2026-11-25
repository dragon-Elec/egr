"""Walk / filter / census parity: the Rust binary is the oracle.

Three layers, same shape as the chunker gate:
  * pure unit tests of the walk and ignore semantics (no binary, no model);
  * a committed golden (tests/fixtures/walk_golden.json) generated from the
    binary over probe/corpus, so the suite means something with `egr` absent;
  * live parity against `$EGR_BIN` (or `egr` on PATH) on scratch copies.

The oracle is `egr index . --dry-run --json`: it walks, filters, chunks and
counts without loading a model, creating `<root>/egr/` or writing anything.
Every parity test runs on a COPY under tmp_path, never the repo's own tree.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from pyegr import walk  # noqa: E402
from pyegr.budget import (  # noqa: E402
    BudgetExceeded,
    MaxBytesExceeded,
    NoTextToSearch,
    projected_seconds,
)

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "walk_golden.json"
PROBE = REPO / "probe" / "corpus"

#: The oracle's fields this lane owns. `root`/`target` name the tree and
#: `model`/`timings_ms` belong elsewhere; `cached_vectors` needs the store.
OWNED = (
    "files_seen",
    "files_would_update",
    "files_unchanged",
    "chunks",
    "bytes",
    "est_seconds",
    "skipped",
)


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


needs_binary = pytest.mark.skipif(_binary() is None, reason="no egr binary to act as oracle")


def _oracle_dry(tree: Path, *args: str, env_extra: dict[str, str] | None = None) -> dict:
    """`egr index . --dry-run --json` inside `tree`, without touching the tree."""
    env = {k: v for k, v in os.environ.items() if k != "ORT_DYLIB_PATH"}
    env["EGR_EMBEDDER"] = "stub"
    env.update(env_extra or {})
    binary = _binary()
    assert binary is not None, "the oracle binary disappeared mid-run"
    proc = subprocess.run(
        [binary, "index", ".", "--dry-run", "--json", *args],
        cwd=tree,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _mine(tree: Path) -> dict:
    result = walk.dry_run(tree.resolve(), tree.resolve())
    return {
        "files_seen": result.files_seen,
        "files_would_update": result.files_would_update,
        "files_unchanged": result.files_unchanged,
        "chunks": result.chunks,
        "bytes": result.bytes,
        "est_seconds": round(result.est_seconds, 2),
        "skipped": dict(result.skipped),
    }


def _build_synthetic(root: Path) -> None:
    """Every skip category plus the four walk exclusions, in one tree.

    Sparse 33 MiB file: `indexable` rejects it on metadata, so nothing reads it.
    """
    (root / "sub").mkdir(parents=True)
    for d in ("hidden", "node_modules", ".git", "target", "egr"):
        (root / d).mkdir(parents=True)
    (root / "a.txt").write_text("alpha beta\ngamma\n")
    (root / "empty.txt").write_bytes(b"")
    (root / "blob.bin").write_bytes(b"nul\x00byte")
    (root / "latin1.txt").write_bytes(b"caf\xe9 latin1\n")
    with (root / "big.txt").open("wb") as fh:
        fh.truncate(33 * 1024 * 1024)
    (root / "ignored.log").write_text("x\n")
    (root / ".hidden.txt").write_text("x\n")
    (root / "hidden" / ".secret.txt").write_text("x\n")
    (root / "sub" / "nested.txt").write_text("x\n")
    (root / ".git" / "config").write_text("x\n")
    (root / "target" / "artifact.txt").write_text("x\n")
    (root / "egr" / "parked.txt").write_text("x\n")
    (root / "node_modules" / "x.js").write_text("x\n")
    (root / ".gitignore").write_text("ignored.log\nnode_modules/\n")


# --------------------------------------------------------------------------
# golden (no binary required)
# --------------------------------------------------------------------------


def test_probe_corpus_matches_the_committed_golden() -> None:
    golden = json.loads(GOLDEN.read_text())["probe_corpus"]
    assert _mine(PROBE) == golden["default"]


def test_chunk_cap_moves_the_golden_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = json.loads(GOLDEN.read_text())["probe_corpus"]
    for cap, key in ((500, "cap_500"), (1000, "cap_1000")):
        monkeypatch.setenv("EGR_CHUNK_MAX_CHARS", str(cap))
        assert _mine(PROBE) == golden[key]


# --------------------------------------------------------------------------
# live parity
# --------------------------------------------------------------------------


@needs_binary
def test_probe_corpus_matches_the_binary(tmp_path: Path) -> None:
    copy = tmp_path / "probe"
    shutil.copytree(PROBE, copy)
    oracle = _oracle_dry(copy)
    mine = _mine(copy)
    for key in OWNED:
        assert mine[key] == oracle[key], f"{key}: {mine[key]} != {oracle[key]}"
    assert mine == {k: oracle[k] for k in OWNED}


@needs_binary
def test_src_copy_matches_the_binary(tmp_path: Path) -> None:
    copy = tmp_path / "src"
    shutil.copytree(REPO / "src", copy)
    oracle = _oracle_dry(copy)
    mine = _mine(copy)
    for key in OWNED:
        assert mine[key] == oracle[key], f"{key}: {mine[key]} != {oracle[key]}"


@needs_binary
def test_every_skip_category_matches_the_binary(tmp_path: Path) -> None:
    tree = tmp_path / "synth"
    tree.mkdir()
    _build_synthetic(tree)
    oracle = _oracle_dry(tree)
    mine = _mine(tree)
    for key in OWNED:
        assert mine[key] == oracle[key], f"{key}: {mine[key]} != {oracle[key]}"
    # The fixture is only meaningful if every branch actually fired.
    assert oracle["skipped"] == {"binary": 1, "too_big": 1, "non_utf8": 1, "failed": 0}
    assert oracle["files_seen"] == 9
    assert oracle["files_would_update"] == 6


@needs_binary
def test_no_ignore_matches_the_binary(tmp_path: Path) -> None:
    tree = tmp_path / "synth"
    tree.mkdir()
    _build_synthetic(tree)
    oracle = _oracle_dry(tree, "--no-ignore")
    mine = walk.dry_run(tree.resolve(), tree.resolve(), no_ignore=True)
    assert mine.files_seen == oracle["files_seen"] == 11
    assert mine.chunks == oracle["chunks"]
    assert mine.bytes == oracle["bytes"]


@needs_binary
def test_chunk_cap_parity_with_the_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "probe"
    shutil.copytree(PROBE, copy)
    for cap in (500, 1000):
        monkeypatch.setenv("EGR_CHUNK_MAX_CHARS", str(cap))
        oracle = _oracle_dry(copy, "--chunk-max-chars", str(cap))
        mine = walk.dry_run(copy.resolve(), copy.resolve())
        for key in ("files_seen", "chunks", "bytes", "est_seconds"):
            got = round(getattr(mine, key), 2) if key == "est_seconds" else getattr(mine, key)
            assert got == oracle[key], f"cap {cap} {key}: {got} != {oracle[key]}"


# --------------------------------------------------------------------------
# walk semantics (no binary)
# --------------------------------------------------------------------------


def _walk_names(root: Path, *, no_ignore: bool = False) -> list[str]:
    stats = walk.FileStats()
    files = walk.collect_files(root.resolve(), root.resolve(), stats, no_ignore)
    return sorted(str(p.relative_to(root.resolve())) for p in files)


def test_gitignore_needs_a_repo_marker(tmp_path: Path) -> None:
    tree = tmp_path / "plain"
    tree.mkdir()
    (tree / "keep.txt").write_text("x\n")
    (tree / "skip.log").write_text("x\n")
    (tree / ".gitignore").write_text("skip.log\n")
    # The crate's `require_git` defaults to TRUE: no .git, no gitignore.
    assert _walk_names(tree) == [".gitignore", "keep.txt", "skip.log"]
    (tree / ".git").mkdir()
    assert _walk_names(tree) == [".gitignore", "keep.txt"]


def test_ignore_file_applies_without_a_repo_and_beats_gitignore(tmp_path: Path) -> None:
    tree = tmp_path / "dotignore"
    tree.mkdir()
    (tree / "keep.txt").write_text("x\n")
    (tree / "drop.log").write_text("x\n")
    (tree / ".ignore").write_text("*.log\n")
    assert _walk_names(tree) == [".ignore", "keep.txt"]
    # Same directory, .ignore whitelists what .gitignore ignores: .ignore wins.
    (tree / ".git").mkdir()
    (tree / ".gitignore").write_text("keep.txt\n")
    (tree / ".ignore").write_text("*.log\n!keep.txt\n")
    assert _walk_names(tree) == [".gitignore", ".ignore", "keep.txt"]


def test_hidden_files_are_content_and_no_ignore_disables_rules(tmp_path: Path) -> None:
    tree = tmp_path / "hidden"
    (tree / "sub").mkdir(parents=True)
    (tree / ".env").write_text("x\n")
    (tree / "sub" / ".secret").write_text("x\n")
    (tree / "drop.log").write_text("x\n")
    (tree / ".ignore").write_text("*.log\n")
    assert _walk_names(tree) == [".env", ".ignore", "sub/.secret"]
    assert _walk_names(tree, no_ignore=True) == [".env", ".ignore", "drop.log", "sub/.secret"]


def test_index_artifacts_and_root_target_dir_are_excluded(tmp_path: Path) -> None:
    tree = tmp_path / "artifacts"
    for d in ("egr", "egr.force-parked", "target", ".git", "sub"):
        (tree / d).mkdir(parents=True)
    for p in ("egr/index.db", "egr.force-parked/index.db", "target/build.o",
              ".git/config", "sub/keep.txt"):
        (tree / p).write_text("x\n")
    assert _walk_names(tree) == ["sub/keep.txt"]


def test_explicit_target_bypasses_ignore_rules(tmp_path: Path) -> None:
    tree = tmp_path / "explicit"
    (tree / "node_modules").mkdir(parents=True)
    (tree / "node_modules" / "x.js").write_text("x\n")
    (tree / ".git").mkdir()
    (tree / ".gitignore").write_text("node_modules/\n")
    stats = walk.FileStats()
    files = walk.collect_files(
        (tree / "node_modules").resolve(), (tree / "node_modules").resolve(), stats
    )
    assert [p.name for p in files] == ["x.js"]
    single = tree / "node_modules" / "x.js"
    assert walk.collect_files(tree.resolve(), single.resolve(), walk.FileStats()) == [single.resolve()]


def test_dir_only_rule_prunes_and_content_glob_does_not(tmp_path: Path) -> None:
    tree = tmp_path / "prune"
    (tree / "doc").mkdir(parents=True)
    (tree / ".git").mkdir()
    (tree / "doc" / "keep.txt").write_text("x\n")
    (tree / "doc" / "drop.txt").write_text("x\n")
    # `doc/**` ignores contents but must not prune doc/, or !doc/keep.txt is lost.
    (tree / ".gitignore").write_text("doc/**\n!doc/keep.txt\n")
    assert _walk_names(tree) == [".gitignore", "doc/keep.txt"]
    # A dir-only rule prunes the whole subtree.
    (tree / ".gitignore").write_text("doc/\n")
    assert _walk_names(tree) == [".gitignore"]


# --------------------------------------------------------------------------
# filter, census, budget
# --------------------------------------------------------------------------


def test_indexable_counts_each_skip_category(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_text("text\n")
    (tmp_path / "blob.bin").write_bytes(b"a\x00b")
    (tmp_path / "latin1.txt").write_bytes(b"caf\xe9")
    with (tmp_path / "big.txt").open("wb") as fh:
        fh.truncate(walk.MAX_FILE_BYTES + 1)
    stats = walk.FileStats()
    assert walk.indexable(tmp_path / "ok.txt", stats) is not None
    assert walk.indexable(tmp_path / "blob.bin", stats) is None
    assert walk.indexable(tmp_path / "latin1.txt", stats) is None
    assert walk.indexable(tmp_path / "big.txt", stats) is None
    assert walk.indexable(tmp_path / "gone.txt", stats) is None
    assert (stats.binary, stats.too_big, stats.non_utf8, stats.failed) == (1, 1, 1, 1)


def test_a_file_of_exactly_the_cap_is_indexable(tmp_path: Path) -> None:
    path = tmp_path / "edge.txt"
    path.write_bytes(b"x" * walk.MAX_FILE_BYTES)
    assert walk.indexable(path, walk.FileStats()) is not None


def test_census_projects_with_the_effective_chunk_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = ("the chunker splits words on line boundaries under the cap\n" * 2000)[:100_000]
    body = body[: 99_999] + "\n"
    (tmp_path / "a.txt").write_text(body)
    monkeypatch.setenv("EGR_CHUNK_MAX_CHARS", "2000")
    wide = walk.census(tmp_path.resolve(), budget_remaining=1e9)
    monkeypatch.setenv("EGR_CHUNK_MAX_CHARS", "500")
    narrow = walk.census(tmp_path.resolve(), budget_remaining=1e9)
    assert wide.est_chunks == pytest.approx(100_000 / 2000)
    assert narrow.est_chunks == pytest.approx(100_000 / 500)
    assert narrow.est_chunks / wide.est_chunks == pytest.approx(4.0)


def test_projection_constants_are_the_measured_ones() -> None:
    assert projected_seconds(1000.0, False, 0) == pytest.approx(
        1000 / 880 + 1000 * 8 / 700_000
    )
    assert projected_seconds(28.0, True, 28) == pytest.approx(
        28 / 880 + 1.5 + 0.02 * 28 + 28 * 8 / 700_000
    )
    # The rerank floor dominates a tiny tree, which is why a --budget under
    # 1.5 s refuses the FIRST file rather than the whole corpus.
    assert projected_seconds(0.0, True, 28) == pytest.approx(1.5)


def test_budget_and_max_bytes_refusals_carry_the_oracle_shape(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("word " * 500)
    with pytest.raises(BudgetExceeded) as excinfo:
        walk.census(tmp_path.resolve(), budget_remaining=0.01)
    message = excinfo.value.message
    assert message.startswith("budget exceeded: quick projects over 0s at ~")
    assert "(0 MB of text)" in message
    assert excinfo.value.hint.endswith("raise --budget")
    with pytest.raises(MaxBytesExceeded) as excinfo:
        walk.census(tmp_path.resolve(), max_bytes=10)
    assert "over --max-bytes 0 MB" in excinfo.value.message
    assert excinfo.value.message.endswith("raise --max-bytes if you have the memory for it")


def test_all_binary_tree_refuses_and_names_the_counts(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    census = walk.census(tmp_path.resolve())
    assert census.files == 0
    with pytest.raises(NoTextToSearch) as excinfo:
        walk.refuse_empty(census)
    assert excinfo.value.message == "no text to search: 1 files, 1 binary, 0 >32MB, 0 non-utf8, 0 failed"


def test_dry_run_writes_nothing_and_uses_the_ported_chunker(tmp_path: Path) -> None:
    tree = tmp_path / "dry"
    tree.mkdir()
    (tree / "a.txt").write_text("alpha\n" * 300)
    result = walk.dry_run(tree.resolve(), tree.resolve())
    assert not (tree / "egr").exists()
    from pyegr.chunker import chunk

    expected = len(chunk((tree / "a.txt").read_text()))
    assert result.chunks == expected
    assert result.bytes == sum(len(c.text.encode()) for c in chunk((tree / "a.txt").read_text()))


def test_ancestor_ignore_files_apply_to_a_named_subtree(tmp_path: Path) -> None:
    (tmp_path / ".ignore").write_text("*.log\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("x\n")
    (sub / "b.log").write_text("x\n")
    assert _walk_names(sub) == ["a.txt"]


def test_git_info_exclude_applies_inside_a_repo(tmp_path: Path) -> None:
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text("*.tmp\n")
    (tmp_path / "a.txt").write_text("x\n")
    (tmp_path / "b.tmp").write_text("x\n")
    assert _walk_names(tmp_path) == ["a.txt"]


def test_nested_repo_boundary_stops_parent_gitignore(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("*.log\n")
    inner = tmp_path / "inner"
    (inner / ".git").mkdir(parents=True)
    (inner / ".gitignore").write_text("*.tmp\n")
    (tmp_path / "outer.log").write_text("x\n")
    (tmp_path / "keep.txt").write_text("x\n")
    (inner / "inner.log").write_text("x\n")  # the parent rule must not reach in
    (inner / "x.tmp").write_text("x\n")
    assert _walk_names(tmp_path) == [
        ".gitignore",
        "inner/.gitignore",
        "inner/inner.log",
        "keep.txt",
    ]


def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    (tmp_path / "real.txt").write_text("x\n")
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")
    assert _walk_names(tmp_path) == ["real.txt"]
