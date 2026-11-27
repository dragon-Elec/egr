"""Which runtime may OPEN an index: the anti-mixing gate (SPEC §2.5).

Port of ``crates/egr-core/src/commands/runtime.rs``. ``model_id`` excludes the
runtime on purpose (same weights, same ceremony), burn stores f32 and ort int8,
and the two populations measure **~0.95 cosine apart**: not a ranking
difference, a different space. One ``vectors.bin`` holding both degrades every
query while every command reports success, so the index's ``meta.runtime`` is
the authority and an explicit pin that contradicts it is REFUSED, never obeyed.

    marker written      pinned runtime   answer
    -----------------   --------------   -----------------------------------
    "burn"              none             burn
    "burn"              ort              refused (names both, both fixes)
    absent (pre-marker) none             ort — the compatibility default
    absent              burn             refused, with the legacy wording
    anything else       any              corrupt-index failure

A FRESH index has no marker and is not this module's business: its runtime is
resolved against the daemon (``index_embed._resolve_seat``), because only a
daemon can say which burn weights it has staged. One refusal function, called
by both ``search`` and ``index`` — two copies of this rule is how the Rust tree
got call sites disagreeing about a socket name.
"""

from __future__ import annotations

from .errors import CommandError

#: The only values ``meta.runtime`` or a pin may hold.
RUNTIMES = ("ort", "burn")

#: A pre-marker index was written by ort in practice (it was the only default).
#: Residual, stated: the old front end also accepted ``--infer-runtime burn``,
#: so a burn-built legacy index is indistinguishable and is served as ort.
#: ``egr index --force`` removes the ambiguity.
LEGACY = "ort"


def parse_marker(stored: str | None) -> str | None:
    """Validate one ``meta.runtime`` value; ``None`` stays ``None``.

    An unparseable marker is a hard error, never a default: a metafile saying
    ``runtme=burn`` is a corrupt index, and guessing ort would serve a query
    vector from the wrong population.
    """
    if stored is None:
        return None
    if stored in RUNTIMES:
        return stored
    raise CommandError(
        f"index meta records runtime {stored!r}, which is not "
        f"{' or '.join(RUNTIMES)} (corrupt index?)",
        hint="rebuild it with `egr index --force`",
    )


def effective(stored: str | None, pinned: str | None) -> str:
    """The runtime an OPEN of an existing index must use.

    ``stored`` is the raw marker (``None`` for a pre-marker index); ``pinned``
    is an explicit ``--infer-runtime``/``EGR_INFER_RUNTIME``, already folded by
    the caller. Returns only when the two agree, or when nothing was pinned.
    """
    if pinned is not None and pinned not in RUNTIMES:
        raise CommandError(
            f"EGR_INFER_RUNTIME={pinned!r} is not a runtime — expected "
            f"{' or '.join(RUNTIMES)}",
            hint="set it to ort or burn, or unset it and let the index decide",
        )
    recorded = parse_marker(stored)
    theirs = recorded or LEGACY
    if pinned is not None and pinned != theirs:
        raise _mismatch(recorded, pinned)
    return pinned or theirs


def _mismatch(recorded: str | None, pinned: str) -> CommandError:
    """The refusal, in the oracle's two shapes (recorded vs pre-marker)."""
    if recorded is not None:
        message = (
            f"index was built with runtime '{recorded}', but this run resolved "
            f"'{pinned}'"
        )
        hint = (
            f"keep this index with `--infer-runtime {recorded}`, or rebuild it on "
            f"'{pinned}' with `egr index --force --infer-runtime {pinned}`"
        )
    else:
        message = (
            "index was built before runtimes were recorded, so it is treated as "
            f"'{LEGACY}'; this run resolved '{pinned}'"
        )
        hint = (
            f"keep the compatibility default with `--infer-runtime {LEGACY}`, or "
            f"rebuild with `egr index --force --infer-runtime {pinned}` if this "
            "index really was burn-built"
        )
    return CommandError(
        message + ". Refusing to mix vector populations: burn (f32) and ort "
        "(int8) vectors measure ~0.95 cosine apart, and the model identity "
        "deliberately excludes the runtime.",
        hint=hint,
    )


__all__ = ["LEGACY", "RUNTIMES", "effective", "parse_marker"]
