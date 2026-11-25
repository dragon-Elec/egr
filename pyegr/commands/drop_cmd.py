"""``egr drop``: remove one path, or the whole index, from a root.

Moved verbatim out of ``pyegr/cli.py`` (2026-11-26). The destructive intent
check is here because it is argv semantics (constraint 8: neither a path nor
``--all``, or both, is an error — never a guess); the removal itself is
:mod:`pyegr.drop`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TextIO

from .. import drop as drop_mod, errors
from ..errors import CommandError, DropIntentError, NotIndexedError


def _cmd_drop(
    ns: argparse.Namespace,
    root: Path,
    *,
    json_mode: bool,
    out: TextIO,
    err: TextIO,
) -> int:
    path = ns.path
    all_ = bool(ns.all)
    # Destructive intent must be unambiguous; both forms are a command
    # failure (exit 1) in the oracle, not the usage class, because the argv is
    # well formed and the ambiguity is semantic.
    if path is not None and all_:
        raise DropIntentError("drop takes either a path or --all, not both")
    if path is None and not all_:
        raise DropIntentError("specify a path or --all")
    try:
        result = drop_mod.drop(root, path=path, all=all_)
    except drop_mod.DropError as exc:
        # The drop layer speaks in its own error type; the CLI owns the envelope
        # vocabulary, so the translation happens here and nowhere else.
        message = str(exc)
        if message.startswith("not indexed:"):
            raise NotIndexedError(message) from exc
        raise CommandError(message) from exc
    if json_mode:
        out.write(errors.encode_json(result.as_json_obj()) + "\n")
    else:
        err.write(result.human() + "\n")
    return 0
