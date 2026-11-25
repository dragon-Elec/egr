"""`drop` parity: same JSON, same removals, and an index the Rust binary still
calls consistent afterwards.

Each case builds two identical stub indexes (one per side), drops on both, compares
stdout and exit code, then asks the oracle `status` whether the rebuilt vector file
still lines up with the DB.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tests.clihelpers import CliResult, run_cli  # noqa: E402

if TYPE_CHECKING:
    from tests.conftest import StubIndexCache


REPO = pathlib.Path(__file__).resolve().parents[1]
CORPUS = REPO / "probe" / "corpus"


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _tree(tmp_path: pathlib.Path, name: str) -> pathlib.Path:
    tree = tmp_path / name
    tree.mkdir()
    for src in sorted(CORPUS.glob("*.rs"))[:3]:
        shutil.copy(src, tree / src.name)
    return tree


def _oracle_drop(exe: str, tree: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [exe, "drop", *args, "--root", str(tree), "--json"],
        capture_output=True, text=True, timeout=300,
    )


def _port_drop(tree: pathlib.Path, *args: str) -> CliResult:
    """The port, in process: same argv, same exit code, no spawn."""
    return run_cli(["drop", *args, "--root", str(tree), "--json"])


def _indexed(source: pathlib.Path, stub_index: StubIndexCache, dest: pathlib.Path) -> pathlib.Path:
    """An oracle-built stub index over ``source``, from the session cache."""
    return stub_index.copy(source, dest, builder="oracle")


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
@pytest.mark.parametrize("target", ["file", "dir", "all"])
def test_drop_matches_the_oracle(
    tmp_path: pathlib.Path, target: str, stub_index: StubIndexCache
) -> None:
    exe = _binary()
    assert exe is not None
    source = _tree(tmp_path, "source")
    mine_tree = _indexed(source, stub_index, tmp_path / "mine")
    ref_tree = _indexed(source, stub_index, tmp_path / "ref")

    first = sorted(p.name for p in ref_tree.iterdir() if p.suffix == ".rs")[0]
    match target:
        case "all":
            ref_args, mine_args = ("--all",), ("--all",)
        case "dir":
            ref_args = (str(ref_tree),)
            mine_args = (str(mine_tree),)
        case _:
            ref_args = (str(ref_tree / first),)
            mine_args = (str(mine_tree / first),)

    theirs = _oracle_drop(exe, ref_tree, *ref_args)
    ours = _port_drop(mine_tree, *mine_args)

    assert ours.returncode == theirs.returncode, (ours.stdout, ours.stderr)
    assert json.loads(ours.stdout) == json.loads(theirs.stdout)

    status = subprocess.run(
        [exe, "--embedder", "stub", "status", "--json", "--root", str(mine_tree)],
        capture_output=True, text=True, timeout=300,
    )
    payload = json.loads(status.stdout)
    assert payload["vectors"] == "consistent", payload
    assert payload["chunks"] == 0 if target in ("dir", "all") else payload["chunks"] >= 0


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
def test_unknown_path_is_a_command_failure(
    tmp_path: pathlib.Path, stub_index: StubIndexCache
) -> None:
    exe = _binary()
    assert exe is not None
    tree = _indexed(_tree(tmp_path, "unknown-source"), stub_index, tmp_path / "unknown")
    missing = str(tmp_path / "not-in-index.txt")

    theirs = _oracle_drop(exe, tree, missing)
    ours = _port_drop(tree, missing)
    assert ours.returncode == theirs.returncode == 1
    assert json.loads(ours.stdout)["error"]["message"] == json.loads(theirs.stdout)["error"]["message"]


@pytest.mark.skipif(_binary() is None, reason="needs the egr binary as oracle")
def test_not_indexed_names_the_root(tmp_path: pathlib.Path) -> None:
    exe = _binary()
    assert exe is not None
    empty = tmp_path / "empty"
    empty.mkdir()
    theirs = _oracle_drop(exe, empty, "--all")
    ours = _port_drop(empty, "--all")
    assert ours.returncode == theirs.returncode == 1
    assert json.loads(ours.stdout)["error"]["message"] == json.loads(theirs.stdout)["error"]["message"]
