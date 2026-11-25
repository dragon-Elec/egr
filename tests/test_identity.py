"""Identity parity: the hashed model_id must equal the Rust side's.

The cache file is the contract — both sides read and write `<dir>/.egr-identity`
as `name \\t len \\t mtime_nanos \\t blake3_hex`. A wrong identity would let the
swap gate compare two different models and pass, which is the failure this test
exists to prevent.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from pyegr.identity import CACHE_NAME, IdentityError, cached_identity, model_id_for  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
F2LLM = REPO / "models" / "f2llm80"


def _binary() -> str | None:
    return os.environ.get("EGR_BIN") or shutil.which("egr")


def _cache_entries(directory: pathlib.Path) -> dict[str, tuple[int, int, str]]:
    out: dict[str, tuple[int, int, str]] = {}
    text = (directory / CACHE_NAME).read_text()
    for line in text.splitlines():
        name, length, mtime, digest = line.split("\t")
        out[name] = (int(length), int(mtime), digest)
    return out


@pytest.mark.skipif(not (F2LLM / CACHE_NAME).is_file(), reason="no identity cache on disk")
def test_cache_hit_returns_the_recorded_hash() -> None:
    entries = _cache_entries(F2LLM)
    for name, (_, _, digest) in entries.items():
        assert cached_identity(F2LLM / name) == digest


@pytest.mark.skipif(not (F2LLM / CACHE_NAME).is_file(), reason="no identity cache on disk")
def test_cache_hit_does_not_rewrite_the_file(tmp_path: pathlib.Path) -> None:
    """A hit must be read-only: rewriting on every call would make an index-only
    run touch the model directory."""
    before = (F2LLM / CACHE_NAME).stat().st_mtime_ns
    entries = _cache_entries(F2LLM)
    name = next(iter(entries))
    cached_identity(F2LLM / name)
    assert (F2LLM / CACHE_NAME).stat().st_mtime_ns == before


def test_miss_hashes_and_records(tmp_path: pathlib.Path) -> None:
    artifact = tmp_path / "blob.bin"
    artifact.write_bytes(b"abc" * 1000)
    first = cached_identity(artifact)
    assert len(first) == 64
    recorded = _cache_entries(tmp_path)["blob.bin"]
    assert recorded[2] == first
    # Second call is a hit and returns the same value.
    assert cached_identity(artifact) == first


def test_size_change_invalidates(tmp_path: pathlib.Path) -> None:
    artifact = tmp_path / "blob.bin"
    artifact.write_bytes(b"x" * 10)
    a = cached_identity(artifact)
    artifact.write_bytes(b"x" * 11)
    b = cached_identity(artifact)
    assert a != b


def test_missing_file_names_itself(tmp_path: pathlib.Path) -> None:
    with pytest.raises(IdentityError) as exc:
        cached_identity(tmp_path / "nope.bin")
    assert "nope.bin" in str(exc.value)


def test_corrupt_cache_line_is_skipped(tmp_path: pathlib.Path) -> None:
    artifact = tmp_path / "blob.bin"
    artifact.write_bytes(b"data")
    (tmp_path / CACHE_NAME).write_text("blob.bin\tnot-a-number\t0\tdeadbeef\n")
    digest = cached_identity(artifact)
    assert digest != "deadbeef"
    assert _cache_entries(tmp_path)["blob.bin"][2] == digest


@pytest.mark.skipif(
    _binary() is None or not (F2LLM / "model_int8.onnx").is_file(),
    reason="needs the binary and f2llm weights",
)
def test_model_id_matches_the_binary() -> None:
    """The composition, not just the hash: `egr status --json` reports the same
    `model` string this module builds."""
    ours = model_id_for(F2LLM, "model_int8.onnx", "tokenizer.json", "f2llm-80m-q8")
    # `index --dry-run` is the cheapest command that reports the identity: it
    # hashes without loading a model. `status` only names a model for an index
    # that already exists.
    exe = _binary()
    assert exe is not None  # the skipif above guarantees it
    out = subprocess.run(
        [exe, "--embedder", "f2llm", "index", "--dry-run", "probe/corpus", "--json"],
        capture_output=True, text=True, timeout=300, cwd=REPO,
    )
    assert out.returncode == 0, out.stderr
    import json

    theirs = json.loads(out.stdout)["model"]
    assert ours == theirs
