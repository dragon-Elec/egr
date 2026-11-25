"""Time and memory budget for the front half of `index` and `quick`.

Ported from `src/quick/route.rs` (`projected_seconds`) and the refusal shapes
in `src/quick/mod.rs`. The constants are the Rust measurements, not tunables:
a difference here moves the point at which `quick` refuses a tree, which is
the only consumer of these numbers.

Module boundary: arithmetic and typed refusals only, importing nothing from
`pyegr`, so `walk` can import this one way and the projection can be tested
with no filesystem.
"""

DEFAULT_UNION_CAP = 28
#: `route::UNION_CAP`. `quick`'s census gate uses THIS cap, not the deep-route
#: cap (`UNION_CAP_NL_LARGE = 40`), because the query shape is unknown until
#: pass 2 has chunked the tree (`plan_with` needs the real chunk count).

DEFAULT_BUDGET_SECONDS = 10.0
DEFAULT_MAX_BYTES = 64 * 1024 * 1024

#: Static leg throughput, measured on this box: 880 chunks/s (route.rs docs).
STATIC_CHUNKS_PER_SECOND = 880.0
#: Rerank: one batch of <= union_cap slices, plus a per-slice term so raising
#: the cap moves the gate honestly. Measured 1.5-2.6 s over the shipped range.
RERANK_FIXED_SECONDS = 1.5
RERANK_SECONDS_PER_SLICE = 0.02
#: Walk+chunk: 11 ms per 1,000 chunks (measured). The Rust comment's old
#: "10 MB/s" prose was a byte model 17.5x off; this follows the code, per chunk.
WALK_SECONDS_PER_CHUNK = 8.0 / 700_000.0

MIB = 1024 * 1024

_NARROW = (
    "narrow <path> to a smaller subtree; or run `egr index <path>` once "
    "and use `egr search` after that (later queries cost ~ms each); or raise {flag}"
)

#: The two gates share the first sentence and differ in the remedy: memory is
#: the caller's to spend ("if you have the memory"), time is not.
_BUDGET_TAIL = "--budget"
_MAX_BYTES_TAIL = "--max-bytes if you have the memory for it"


class Refusal(Exception):
    """A resource gate said no. The CLI renders `message` plus `hint`, exit 1.

    Typed per family below so a caller and a test can branch on the gate
    without string-matching the text, while the text stays oracle-shaped.
    """

    hint: str = ""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if hint is not None:
            self.hint = hint


class BudgetExceeded(Refusal):
    """The projection overran `--budget`; refused before any body is read."""

    def __init__(self, message: str) -> None:
        super().__init__(message, _NARROW.format(flag=_BUDGET_TAIL))


class MaxBytesExceeded(Refusal):
    """The accepted text overran `--max-bytes`; the O(1) memory guard fired."""

    def __init__(self, message: str) -> None:
        super().__init__(message, _NARROW.format(flag=_MAX_BYTES_TAIL))


class NoTextToSearch(Refusal):
    """The census found zero textual files (an all-binary tree)."""


def projected_seconds(chunks: float, rerank: bool, union_cap: int) -> float:
    """Project a run's seconds from a chunk count, before any embedding.

    A refusal gate, not a promise. `index --dry-run` passes `rerank=False,
    union_cap=0`; `quick` passes its plan's rerank flag and union cap.
    """
    static_s = chunks / STATIC_CHUNKS_PER_SECOND
    rerank_s = (
        RERANK_FIXED_SECONDS + RERANK_SECONDS_PER_SLICE * min(chunks, float(union_cap))
        if rerank
        else 0.0
    )
    walk_s = chunks * WALK_SECONDS_PER_CHUNK
    return static_s + rerank_s + walk_s


def budget_message(budget_remaining: float, est_chunks: float, text_bytes: int) -> str:
    """The exact `bail!` text from `census`.

    Integers are Rust `as u64` truncations, including the budget: `--budget
    0.001` names "0s", which looks odd and is what the oracle prints.
    """
    return (
        f"budget exceeded: quick projects over {int(budget_remaining)}s at "
        f"~{int(est_chunks)} chunks ({text_bytes // MIB} MB of text) — "
        + _NARROW.format(flag=_BUDGET_TAIL)
    )


def max_bytes_message(text_bytes: int, max_bytes: int) -> str:
    """The exact `bail!` text from `census` when the memory guard fires."""
    return (
        f"quick would retain {text_bytes // MIB} MB of text, over --max-bytes "
        f"{max_bytes // MIB} MB — " + _NARROW.format(flag=_MAX_BYTES_TAIL)
    )


def empty_message(
    *, files: int, binary: int, too_big: int, non_utf8: int, failed: int
) -> str:
    """The exact `bail!` text from `quick::run` when the census found no text.

    Names every counter: "no text to search" with no numbers made an all-binary
    tree indistinguishable from a broken path.
    """
    return (
        f"no text to search: {files} files, {binary} binary, {too_big} >32MB, "
        f"{non_utf8} non-utf8, {failed} failed"
    )
