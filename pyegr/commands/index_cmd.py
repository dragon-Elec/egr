"""``egr index``: build or update an index, and its ``--dry-run`` plan.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). The dry run is here rather
than in :mod:`pyegr.walk` because it is argv policy: it reuses the walk's shared
counts and folds the oracle's key order and model identity in at the edge.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import TextIO

from .. import errors, walk
from ..errors import InvalidValueError, UsageError
from ..identity import known_model_id
from .shared import default_embedder, no_daemon_requested


def _cmd_index(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    force = bool(ns.force)
    dry_run = bool(ns.dry_run)
    # CLI.md: --force exists to wipe an index and a dry run writes nothing, so
    # the pair has no meaning to guess. Usage (exit 2), not a command failure.
    if force and dry_run:
        raise UsageError("--force has nothing to wipe under --dry-run (drop one of them)")

    chunk_max = ns.chunk_max_chars
    clamped = None
    if chunk_max is not None:
        clamped = min(20_000, max(500, chunk_max))
        if clamped != chunk_max:
            err.write(f"warning: --chunk-max-chars clamped to {clamped}\n")
    doc_title = ns.doc_title
    if doc_title is not None and doc_title not in ("none", "file", "parent"):
        raise InvalidValueError(
            f"--doc-title must be none, file or parent (got '{doc_title}')"
        )

    target = walk.canonical(Path(ns.path))
    # `--root` absent means the index lives beside the target: the target
    # itself for a directory, its PARENT for a named file (`<file>/egr` cannot
    # exist). Same rule as `Cmd::Index` in the oracle's main.rs.
    if getattr(ns, "root", None) is not None:
        index_root = root
    else:
        index_root = target if target.is_dir() else target.parent

    # The chunker, the ceremony digest and the embedder all read these from the
    # environment; the oracle's Config::apply has written the resolved value
    # before dispatch. Setting them in ONE place keeps the dry run and the real
    # run on one value, and makes `--doc-title none` actually re-key the index
    # (the digest reads EGR_DOC_TITLE, not argv).
    if clamped is not None:
        os.environ["EGR_CHUNK_MAX_CHARS"] = str(clamped)
    if doc_title is not None:
        os.environ["EGR_DOC_TITLE"] = {
            "none": "",
            "file": "file",
            "parent": "parent",
        }[doc_title]
    if getattr(ns, "allow_truncation", False):
        os.environ["EGR_ALLOW_TRUNCATION"] = "1"
    max_tokens = getattr(ns, "max_tokens", None)
    if max_tokens is not None:
        os.environ["EGR_MAX_TOKENS"] = str(max_tokens)

    if not dry_run:
        # Local import: this pulls numpy and the ETL path, which a dry run and
        # every other read verb must not pay for at start-up.
        from .. import index as index_cmd

        return index_cmd.run(
            target=target,
            root=index_root,
            force=force,
            no_ignore=bool(ns.no_ignore),
            backend=getattr(ns, "embedder", None) or default_embedder(),
            # The flag, then the persisted env form. The oracle folds both into
            # the resolved config before dispatch; this front end does not, so a
            # reader that skipped the env would build the wrong runtime under
            # `EGR_INFER_RUNTIME=burn egr index .`.
            runtime=getattr(ns, "infer_runtime", None)
            or os.environ.get("EGR_INFER_RUNTIME"),
            no_daemon=no_daemon_requested(ns),
            json_mode=json_mode,
            quiet=bool(getattr(ns, "quiet", False)),
            out=out,
            err=err,
        )

    backend = getattr(ns, "embedder", None) or default_embedder()
    model = known_model_id(backend)

    # The real run refuses a chunk cap the model cannot attend to; a dry run that
    # predicted a cap the run would refuse is the same class of lie as a read
    # creating state. Same check, same message, same exit.
    #
    # The MESSAGE is byte-identical to the binary; the HINT is not. The oracle's
    # hint here is a suffix of its own message ("note that attention cost grows
    # …"), because its `default_hint` falls through to the else arm and something
    # upstream re-splits the text. Ours names the three real remedies, which is
    # what the field is for.
    from .. import index_embed

    index_embed.preflight(backend, chunk_max or 2000, via_daemon=False)
    started = time.perf_counter()
    plan = walk.dry_run(index_root, target, no_ignore=bool(ns.no_ignore))
    walk_ms = int((time.perf_counter() - started) * 1000)
    total_ms = int((time.perf_counter() - started) * 1000)

    obj = plan.as_json_obj()
    # The oracle's key ORDER with `model` and `timings_ms` folded in; byte parity
    # is the contract, so insertion order is load-bearing here.
    ordered: dict[str, object] = {
        "dry_run": True,
        "wrote": False,
        "root": obj["root"],
        "target": obj["target"],
        "model": model,
        "files_seen": obj["files_seen"],
        "files_would_update": obj["files_would_update"],
        "files_unchanged": obj["files_unchanged"],
        "chunks": obj["chunks"],
        "bytes": obj["bytes"],
        "cached_vectors": obj["cached_vectors"],
        "est_seconds": obj["est_seconds"],
        "skipped": obj["skipped"],
        "timings_ms": {"walk": walk_ms, "total": total_ms},
    }
    if json_mode:
        # The shared encoder: compact separators and no ASCII escaping, which is
        # what makes the oracle's bytes reproducible for non-ASCII paths.
        out.write(errors.encode_json(ordered) + "\n")
    else:
        err.write(
            f"would index {ordered['files_would_update']} files / "
            f"{ordered['chunks']} chunks ({ordered['bytes']} bytes) "
            f"in ~{ordered['est_seconds']}s; wrote nothing\n"
        )
    return 0
