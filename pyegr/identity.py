"""Artifact identity: the hashed `model_id` and its on-disk cache.

Ported from `src/artifacts.rs`. The identity is what the index swap gate compares
and what a daemon client must name before loading anything, so it has to match the
Rust side exactly: blake3 over the file bytes, cached on `(len, mtime_nanos)` in
`<dir>/.egr-identity` as one tab-separated line per artifact.

Cache format, written by both sides:

    name \\t len \\t mtime_nanos \\t blake3_hex
"""

from __future__ import annotations

import pathlib

import blake3

from .models_root import ENV as MODELS_ENV, ModelsRootError, models_root

CACHE_NAME = ".egr-identity"


class IdentityError(Exception):
    """An artifact cannot be identified: missing, unreadable, or a broken cache
    that could not be repaired."""


def _stat_key(path: pathlib.Path) -> tuple[int, int]:
    try:
        md = path.stat()
    except OSError as exc:
        raise IdentityError(f"stat {path} for identity hash: {exc}") from exc
    return md.st_size, md.st_mtime_ns


def read_cache(directory: pathlib.Path) -> dict[str, tuple[int, int, str]]:
    """Parse `<dir>/.egr-identity`. A malformed line is skipped, exactly like the
    Rust reader — a corrupted cache must degrade to a full hash, never to a wrong
    identity."""
    out: dict[str, tuple[int, int, str]] = {}
    try:
        text = (directory / CACHE_NAME).read_text()
    except OSError:
        return out
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        name, length, mtime, digest = parts
        try:
            out[name] = (int(length), int(mtime), digest)
        except ValueError:
            continue
    return out


def hash_file(path: pathlib.Path) -> str:
    h = blake3.blake3()
    try:
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
    except OSError as exc:
        raise IdentityError(f"hash {path}: {exc}") from exc
    return h.hexdigest()


def cached_identity(path: pathlib.Path) -> str:
    """blake3 hex of one file, cached on (len, mtime_nanos).

    A cache hit avoids re-hashing an 80 MB weights blob on every invocation;
    a miss (new file, changed size or mtime, absent cache) hashes and rewrites.
    The rewrite is atomic-in-effect: the whole file is rewritten from the parsed
    entries plus the new one, so a concurrent reader sees one version or the
    other.
    """
    length, mtime = _stat_key(path)
    directory = path.parent
    name = path.name

    entries = read_cache(directory)
    hit = entries.get(name)
    if hit is not None and hit[0] == length and hit[1] == mtime:
        return hit[2]

    digest = hash_file(path)
    entries[name] = (length, mtime, digest)
    payload = "".join(
        f"{n}\t{ln}\t{mt}\t{h}\n" for n, (ln, mt, h) in sorted(entries.items())
    )
    try:
        (directory / CACHE_NAME).write_text(payload)
    except OSError:
        # A read-only artifact directory is not a failure: the hash is correct,
        # only the cache is lost. Say nothing to the user; the next call pays.
        pass
    return digest


def model_id_for(directory: pathlib.Path, weights: str, tokenizer: str, prefix: str) -> str:
    """`<prefix>:<weights[:16]>:<tokenizer[:16]>` — the Rust `model_id_for` shape."""
    w = cached_identity(directory / weights)
    t = cached_identity(directory / tokenizer)
    return f"{prefix}:{w[:16]}:{t[:16]}"


#: Embedders whose artifacts we ship, with the prefix the Rust registry uses.
#: The first field is the SUBDIRECTORY under the resolved models root; adding a
#: model is one line here, the same as adding a registry entry.
_KNOWN: dict[str, tuple[str, str, str, str]] = {
    # cli name -> (subdirectory, weights, tokenizer, prefix)
    "f2llm": ("f2llm80", "model_int8.onnx", "tokenizer.json", "f2llm-80m-q8"),
}


def known_model_id(embedder: str) -> str:
    """The `model` string for an embedder name, without loading anything.

    `stub` is synthetic and needs no artifacts. Any other name must be in
    `_KNOWN`; an unknown one is an error rather than a silently wrong identity,
    because a wrong identity is what the swap gate exists to catch.

    Artifact paths come from :func:`pyegr.models_root.models_root`, so a wheel
    install works the same as an editable one. A missing artifact is named here,
    with the directory and the variable that would fix it, instead of escaping
    as a bare ``stat`` failure.
    """
    if embedder == "stub":
        return "stub-256"
    entry = _KNOWN.get(embedder)
    if entry is None:
        raise IdentityError(
            f"no identity for embedder '{embedder}' — add it to _KNOWN with its "
            "artifact paths and Rust prefix"
        )
    directory_name, weights, tokenizer, prefix = entry
    root = models_root()
    directory = root / directory_name
    missing = [
        str(path)
        for path in (directory / weights, directory / tokenizer)
        if not path.is_file()
    ]
    if missing:
        raise ModelsRootError(
            f"model artifacts for '{embedder}' are missing: {', '.join(missing)}",
            hint=f"stage them under {root}/{directory_name}/, or point "
            f"{MODELS_ENV} at the directory that holds {directory_name}/",
        )
    return model_id_for(directory, weights, tokenizer, prefix)
