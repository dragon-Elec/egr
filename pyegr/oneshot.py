"""The one-shot scorer: `egr-gpu --oneshot`, one request per child, then exit.

The daemon's answer on a box where nobody started one. `egr` does not link
burn, so a scorer lives in `egr-gpu`; the child loads it, answers one `Score`
frame and exits (`crates/egr-core/src/daemon/oneshot.rs`). The wire is
`egr-proto`'s — a 4-byte big-endian length then JSON — so this client reuses
:mod:`pyegr.wire` and cannot disagree with the child about the encoding.

Three things are deliberate, and each is the Rust client's behaviour rather
than a choice made here:

* **The child resolves the judge seat's runtime.** `runtime` travels as
  ``None`` unless the caller pinned one with ``--infer-runtime``; a parent-side
  answer would either pin a downgrade or pay a wgpu probe per run
  (``remote/oneshot.rs``).
* **stderr is INHERITED.** A missing Vulkan adapter is explained by the child
  and nowhere else; capturing it would turn that into a dead pipe.
* **The deadline kills the child.** 120 s: a cold Vulkan compile measures in
  the seconds, and an unanswered pipe must surface as an error, not a `quick`
  that never returns.

Cost: the model load is paid per invocation (hs1 measured 1,126-1,576 ms on
Vulkan plus its first forward), against ~2 ms for a warm daemon round trip.
That is why this is the fallback and not the default.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import wire
from .errors import CommandError

#: The Rust resolver's override (`daemon/binary.rs::ENV_BIN`). Same variable,
#: never a new one.
BIN_ENV = "EGR_GPU_BIN"
#: The artifact that holds every model. `egr` execs it for `serve`.
BIN_NAME = "egr-gpu"

#: Load + forward, and nothing more. A wedged child must become an error.
TIMEOUT_S = 120.0

_MISSING_HINT = (
    f"install `{BIN_NAME}` beside the `egr` on PATH (`cargo build -p egr-gpu` in a "
    f"checkout), or point {BIN_ENV} at its path"
)


def resolve_gpu_bin() -> Path:
    """`egr-gpu`'s path: the override, then `egr`'s sibling, else a refusal.

    Two steps, in the order the brief and `daemon/binary.rs` agree on:

    1. ``EGR_GPU_BIN`` — STRICT. Rust's ``path_fallback`` silently uses the
       sibling when the override is not a file (the one-shot child replaced an
       in-process load that never read the variable at all). Here a typo'd
       override is refused by name instead: this module has no sibling of its
       own to fall back on (`pyegr` is a Python entry point, not a binary in
       `target/`), so the only other candidate is a different file the caller
       did not ask for. Silence would be the class of repair this repo bans.
    2. the `egr-gpu` sitting beside the `egr` on PATH — the shipped layout.
    3. a refusal listing both remedies.
    """
    override = os.environ.get(BIN_ENV)
    if override is not None:
        path = Path(override)
        if not path.is_file():
            raise CommandError(
                f"{BIN_ENV}={override} is not a file — point it at the `{BIN_NAME}` binary",
                hint=f"unset {BIN_ENV} to use the `{BIN_NAME}` beside the `egr` on PATH",
            )
        return path
    egr = shutil.which("egr")
    sibling = Path(egr).parent / BIN_NAME if egr else None
    if sibling is not None and sibling.is_file():
        return sibling
    tried = f"{sibling}" if sibling is not None else "`egr` is not on PATH"
    raise CommandError(
        f"the one-shot scorer needs `{BIN_NAME}` and it was not found ({tried})",
        hint=_MISSING_HINT,
    )


class _Pipe:
    """The `recv` shape :func:`pyegr.wire.read_frame` consumes, over finished bytes.

    A `subprocess.run` pipe is drained before the frame is parsed, so the
    deadline is the child's whole lifetime and the reader below only has to
    advance an offset. Reusing `wire.read_frame` keeps ONE copy of the framing
    rules (length prefix, 64 MiB cap, truncation is an error).
    """

    __slots__ = ("_data", "_offset")

    def __init__(self, data: bytes) -> None:
        self._data = memoryview(data)
        self._offset = 0

    def recv(self, size: int) -> bytes:
        piece = bytes(self._data[self._offset : self._offset + size])
        self._offset += len(piece)
        return piece


@dataclass(slots=True)
class OneshotScorer:
    """A `ScoreTransport` that answers from a fresh child every call.

    Structurally the same object `pyegr.quick_run` already drives
    (``score(query, documents, *, model_id, runtime, timeout) -> ScoreReply``),
    so the judge arm is unchanged between the daemon and this transport. The
    model identity travels with EVERY request (constraint 5): the child could
    load a different default, and a score that does not name its model is the
    swap the gate exists to refuse.
    """

    bin: Path
    name: str
    #: An explicit `--infer-runtime`, or ``None``: the child owns the seat.
    runtime: str | None = None

    @classmethod
    def open(cls, name: str, *, runtime: str | None = None) -> "OneshotScorer":
        """Bind to the binary. Cheap: nothing is spawned until `score`."""
        return cls(bin=resolve_gpu_bin(), name=name, runtime=runtime)

    def score(
        self,
        query: str,
        documents: tuple[str, ...] | list[str],
        *,
        model_id: str | None = None,
        runtime: str | None = None,
        timeout: float | None = None,
    ) -> wire.ScoreReply:
        """One `Score` round trip to a child that exits when it answers."""
        if model_id is None:
            raise CommandError(
                f"the one-shot scorer `{self.name}` was given no model_id",
                hint="name the judge's artifact identity; the child's default is not "
                "a substitute for the identity this run resolved",
            )
        items = tuple(documents)
        request = wire.ScoreRequest(
            query=query,
            documents=items,
            model_id=model_id,
            runtime=runtime if runtime is not None else self.runtime,
        )
        payload = wire.encode_frame(request)
        deadline = TIMEOUT_S if timeout is None else timeout
        try:
            proc = subprocess.run(
                [str(self.bin), "--oneshot"],
                input=payload,
                stdout=subprocess.PIPE,
                # Inherited on purpose: see the module docstring.
                stderr=None,
                timeout=deadline,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise CommandError(
                f"the one-shot scorer ({self.bin}) did not answer within "
                f"{deadline:g}s — killed",
                hint="re-run; if it repeats, check `egr status` for a daemon that can "
                "serve the judge, or the child's stderr above",
            ) from exc
        except OSError as exc:
            raise CommandError(
                f"spawn {self.bin} --oneshot: {exc}",
                hint=f"check {BIN_ENV} and that the binary is executable",
            ) from exc

        try:
            body = wire.read_frame(_Pipe(proc.stdout))
        except wire.WireError as exc:
            raise CommandError(
                f"the one-shot scorer ({self.bin}) exited {proc.returncode} without a "
                f"reply frame: {exc}",
                hint="its stderr is above; a refusal there names the missing artifact or "
                "adapter",
            ) from exc
        try:
            reply = wire.decode_response(body)
        except wire.WireError as exc:
            raise CommandError(
                f"the one-shot scorer ({self.bin}) sent an undecodable reply: {exc}",
                hint="this client and that child disagree about the protocol; rebuild "
                f"`{BIN_NAME}`, or point {BIN_ENV} at a matching one",
            ) from exc

        if isinstance(reply, wire.ErrorReply):
            # The child's own refusal text: it names the missing artifact, the
            # absent adapter, or the token cap, and a paraphrase would lose it.
            raise CommandError(
                f"one-shot scorer refused the request: {reply.message}",
                hint=reply.hint or "the scorer declined the request",
            )
        if not isinstance(reply, wire.ScoreReply):
            raise CommandError(
                f"unexpected reply from the one-shot scorer: {type(reply).__name__}",
                hint="`egr-gpu --oneshot` answers Score only",
            )
        if len(reply.scores) != len(items):
            raise CommandError(
                f"the one-shot scorer `{self.name}` returned {len(reply.scores)} logits "
                f"for {len(items)} documents",
                hint="this is a child bug; rebuild the binary and retry",
            )
        return reply


__all__ = ["BIN_ENV", "BIN_NAME", "TIMEOUT_S", "OneshotScorer", "resolve_gpu_bin"]
