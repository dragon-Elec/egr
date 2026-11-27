"""`serve` and `--check-burn`: the two verbs that are not Python's to implement.

Both are the inference lane's. `egr-gpu` owns the socket, the residents and the
burn numerics gate, so this front end does exactly what the Rust front end does:
replace itself with that binary and forward argv verbatim. Nothing is parsed
here, because anything parsed here is a second definition of the daemon's flag
surface and the two would drift.

Why an exec and not a subprocess: the daemon must receive signals (SIGTERM on
`serve --stop`, Ctrl-C on a foreground serve) and must own its stdout/stderr.
A wrapper that stayed resident would have to forward all of that, and would add
a process to a path whose whole point is one process per socket.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence

from ..errors import CommandError

GPU_BIN_ENV = "EGR_GPU_BIN"
GPU_BIN_NAME = "egr-gpu"


#: Global options that consume the NEXT argv token. Without this list a
#: value would be mistaken for the subcommand, so `egr --root /tmp serve` would
#: stay in the Python front end and fail in argparse instead of reaching the
#: daemon. Only options that can legally precede the subcommand are here.
_VALUE_OPTS = frozenset(
    {
        "--root",
        "--embedder",
        "--infer-runtime",
        "--threads",
        "--attention-units",
        "--max-tokens",
        "--chunk-overlap-lines",
        "--socket",
        "--idle",
    }
)


def wants_daemon(argv: Sequence[str]) -> bool:
    """Does this invocation belong to `egr-gpu`?

    Two cases only: the `serve` subcommand, and the `--check-burn` gate, and
    only as the FIRST POSITIONAL. `egr quick "how do I serve a file" .` is a
    query, not a daemon request, so scanning every token for ``serve`` would
    exec the daemon with a question. Both are matched before argparse because
    their flags reach the daemon untouched — a Python parser that does not know
    ``--idle`` would reject the daemon's own flag.
    """
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            return False
        if token == "serve":
            return True
        if token == "--check-burn" or token.startswith("--check-burn="):
            # The mode follows as a separate token and is forwarded verbatim.
            return True
        if token.startswith("-"):
            if "=" not in token and token in _VALUE_OPTS:
                index += 2  # skip the option's value
            else:
                index += 1
            continue
        # The first positional is the subcommand, and it is not a daemon verb.
        return False
    return False


def resolve_gpu_binary() -> str:
    """The `egr-gpu` binary: env pin, then a sibling of this front end, then PATH.

    The env pin is what the repo launchers set, and it is checked even when it
    does not exist — a wrong pin must fail loudly rather than silently running a
    different build than the caller asked for.
    """
    pinned = os.environ.get(GPU_BIN_ENV)
    if pinned:
        if not os.access(pinned, os.X_OK):
            raise CommandError(
                f"{GPU_BIN_ENV}={pinned} is not an executable file",
                hint=f"unset {GPU_BIN_ENV} to use the binary beside this front end, "
                "or point it at a built `egr-gpu`",
            )
        return pinned
    here = os.path.dirname(os.path.abspath(sys.argv[0] or ""))
    beside = os.path.join(here, GPU_BIN_NAME)
    if os.access(beside, os.X_OK):
        return beside
    found = shutil.which(GPU_BIN_NAME)
    if found:
        return found
    raise CommandError(
        f"cannot find `{GPU_BIN_NAME}`: it is the inference daemon and it is a "
        "separate binary",
        hint=f"set {GPU_BIN_ENV} to the built `{GPU_BIN_NAME}`, or build it "
        "(cargo build --release --workspace)",
    )


def exec_gpu(argv: Sequence[str]) -> int:
    """Replace this process with `egr-gpu`, argv forwarded verbatim."""
    binary = resolve_gpu_binary()
    args = [binary, *argv]
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        os.execv(binary, args)
    except OSError as exc:
        raise CommandError(
            f"exec {binary}: {exc.strerror or exc}",
            hint="the daemon binary exists but could not be started; check its "
            "permissions and that it is the right architecture",
        ) from exc
    return 0  # unreachable: execv does not return
