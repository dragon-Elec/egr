"""Query-shape routing for `quick`, ported from `src/quick/route.rs`.

Deterministic, no model call. Identifier-ish queries (path separators, `::`,
snake_case, camelCase, SCREAMING_CASE, error-code patterns) get a shallower
static candidate pool WITH the BM25 leg; natural-language queries get a deeper
static pool and let the semantic side lead.

Why the direction of the default matters: equal-weight RRF of static+BM25
measured 4x worse than static alone on paraphrase queries because BM25 scores
zero there and dilutes. So the union is per-leg quotas, and the identifier
direction is nearly harmless when wrong (a natural query misrouted to depth 15
+ BM25 still finds its answer; the reverse direction pays the 4x dilution).

Two port notes, both deliberate:

* `str.isalnum()` stands in for Rust's `char::is_alphanumeric()`. They differ
  only on non-ASCII combining marks; every probe and CoREB query is ASCII, so
  no measured verdict moves (see `tests/test_quick_route.py`).
* `words_of()` is `str::split_whitespace()`, NOT `str.split()`. Python counts
  U+001C..U+001F as whitespace and Rust does not, so a body carrying the ASCII
  record separators would slice into different words here than in the oracle.
  `str.split()` is never used on query or body text in this package.
* `Overrides` fields are `None` for "auto". Never use `or` on them: `0` is a
  legal `bm25_quota` (it disables the leg) and is falsy in Python.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Cap on the deduped union of static | BM25 candidates (the shipped default;
#: the live value comes from `--union-cap` via :class:`Overrides`).
UNION_CAP = 28

#: Query-shape default depths/quotas. Named constants so the override path and
#: the route path cannot drift.
DEPTH_IDENT = 15
DEPTH_NL = 25
QUOTA_IDENT = 10
QUOTA_NL = 0

#: NL depth on a corpus LARGE ENOUGH that the widened static draw is not drawing
#: from a corpus barely larger than the union it fills, and the cap that goes
#: WITH it. The measured D40 arm ran `--static-depth 40 --union-cap 40`; at the
#: shallow cap of 28 the union truncation would cut answers sitting at static
#: ranks 29-33 of the widened band.
DEPTH_NL_LARGE = 40
UNION_CAP_NL_LARGE = 40

#: Word count above which a query is natural language whatever tokens it
#: contains. Six covers `access_token refresh_token` (2),
#: `rss_mb latency_ms` (2) and `docker push registry.example.com` (3) with room
#: to spare, while a question is a sentence.
MAX_IDENT_WORDS = 6

#: Bound on the SCREAMING_CASE clause, in CHARS (the Rust original compared
#: `t.len()`, i.e. UTF-8 bytes, so the same query got a different verdict
#: depending on its alphabet). 40 is reasoned, not measured: it bounds the
#: 6-word gate's overreach.
SCREAMING_MAX_CHARS = 40

#: Rust's `White_Space` property, which is what `str::split_whitespace()` uses.
#: `str.split()` also breaks on U+001C..U+001F, so a log body carrying those
#: record separators would split differently here than in the oracle.
_WHITE_SPACE = (
    "\t\n\x0b\x0c\r \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
)
_NON_SPACE = re.compile(f"[^{_WHITE_SPACE}]+")


def words_of(text: str) -> list[str]:
    """`str::split_whitespace()`: no empty tokens, Rust's whitespace set."""
    return _NON_SPACE.findall(text)


@dataclass(frozen=True, slots=True)
class Overrides:
    """Explicit `--static-depth` / `--bm25-quota` / `--union-cap` values.

    `None` means "use the query-shape default" (`auto`). An explicit value
    overrides the router for BOTH query shapes -- that is the point of a knob.
    """

    static_depth: int | None = None
    bm25_quota: int | None = None
    union_cap: int | None = None


@dataclass(frozen=True, slots=True)
class Plan:
    """What the router decided for one run."""

    #: How many static (potion) hits feed the union.
    static_depth: int
    #: How many BM25 hits feed the union. 0 disables the FTS build+query.
    bm25_quota: int
    #: Cap on the deduped union of the two legs (`--union-cap`).
    union_cap: int
    #: Whether the judge stage runs at all (`--fast` skips it).
    rerank: bool
    #: Diagnostics, never rendered: which shape was detected and whether the
    #: deep NL route fired. Kept on the plan so a caller's log or a test does
    #: not have to re-run the predicate to know why the depths are these.
    ident: bool = False
    deep: bool = False


def identifierish(q: str) -> bool:
    """Deterministic query-shape test: identifier-ish or error-code-shaped.

    **A query longer than MAX_IDENT_WORDS is natural language, full stop.**
    That gate is a bug fix, not a refinement (2026-11-20). The previous
    predicate judged case and separators over the WHOLE query, so any
    capitalised English sentence looked mixed-case and a sentence-ending period
    counted as a path separator. Measured before the fix: CoREB's 120
    natural-language queries routed identifier-ish 120/120, NL 0/120 -- the NL
    leg was unreachable for exactly the queries it exists for.

    Scoping the token tests to words was tried first and was not enough: CoREB
    sentences legitimately contain `hubs_count` and `scores[i]`, so 115/120
    still routed identifier. Length is the property that separates the shapes.

    After the fix: CoREB 120/120 route NL, and the probe routes 13 of its 50
    queries identifier-ish. That 13 is NOT the set a reader would assume:
    before the word gate the same predicate accepted 18. `EGR2 calibration
    scales` is one of the 13 and is held ONLY by the all-caps branch of
    `interior_cap` -- see the note there; deleting it loses a probe answer.
    """
    t = q.strip()
    if not t:
        return False
    words = words_of(t)
    # THE SHAPE GATE. A sentence is NL however many identifiers it mentions.
    if len(words) > MAX_IDENT_WORDS:
        return False
    has_sep = "/" in t or "::" in t or "_" in t or interior_dot(t)
    chars = [c for c in t if c.isalnum()]
    if not chars:
        # e.g. "a::b" -- separators alone still smell like a path.
        return has_sep
    has_upper = any(c.isupper() for c in chars)
    has_lower = any(c.islower() for c in chars)
    # `interior_cap` is true for a capital INSIDE a word (`getUserById`,
    # `maxUnavailable`) AND for an ALL-CAPS token (`EGR2`, `HTTP`, `TLS`) -- an
    # acronym's capitals are interior to the word too, so the acronym case is
    # this branch, not "mixed case".
    #
    # The acronym branch is LOAD-BEARING, measured 2026-11-23. An acronym is a
    # lexical token, and only the identifier route carries the BM25 quota
    # (QUOTA_IDENT vs QUOTA_NL = 0). `EGR2 calibration scales` (probe idx 30 ->
    # `store.rs`) is the one probe query this clause decides; at k=25 on
    # `probe/corpus`, depth 15/quota 10 returns it at rank 1 and 25/0 or 40/0
    # does not return it at all. Routing it NL turns a rank-1 answer into a
    # miss. So: correct the DOC, never the predicate. Do not delete this
    # clause, do not narrow it -- `test_acronym_branch_is_load_bearing` names
    # the query it holds.
    interior_cap = any(any(c.isupper() for c in w[1:]) for w in words)
    mixed_case = interior_cap or (has_upper and has_lower and len(words) == 1)
    screaming = all(not c.islower() for c in chars)
    # camelCase: an uppercase letter at a non-word-start position, right after
    # a lowercase letter or a digit.
    camel = False
    prev: str | None = None
    for c in t:
        if c.isupper() and prev is not None and (prev.islower() or prev.isdigit()):
            camel = True
            break
        prev = c
    # "Any digit anywhere, in a query of one or two words" -- NOT "a digit
    # inside a word". Shapes it is for: `v1`, `sha 3f2a`, `usb 2-3`, `HTTP 502`.
    # Reachable false positives are `part 2`, `step 5`, `version 3`; that
    # direction is the deliberate one (an identifier misroute is nearly
    # harmless, the reverse costs 4x), so it is a named cost, not a bug.
    short_with_digit = any(c.isdigit() for c in t) and len(words) <= 2
    # SCREAMING_CASE, bounded in CHARS so a long all-caps phrase is still a
    # phrase. Only decides when nothing else fires: `interior_cap` holds any
    # token with a second uppercase letter and `short_with_digit` holds any
    # 1-2 word digit query, so the diverging shape is 3+ words of one multibyte
    # capital followed by digits.
    screaming_code = screaming and len(t) <= SCREAMING_MAX_CHARS
    return has_sep or camel or mixed_case or screaming_code or short_with_digit


def interior_dot(t: str) -> bool:
    """Does a `.` separate names here, or end a sentence?

    A `.` is a path/namespace separator only when it is INTERIOR to a token: a
    name-like segment before it (two or more alphanumerics) and at least one
    alphanumeric after it. That keeps `main.c`, `html.parser`,
    `registry.example.com` and `192.168.1.1` identifier-ish, and sends the
    sentence period to NL: `file.` and `step 2. run` have nothing after the
    dot, and `e.g. this` is the case that forced the length clause -- its dot
    IS alphanumeric-on-both-sides, but an abbreviation is single letters around
    its dots, so the left segment is one char and it does not count.

    A dot RUN of two or more (`0..10`, a Rust range) is one separator as a
    unit. A bare `..` is not: there is no name on either side to separate.

    Named cost: a LEADING dot does not separate, so `.gitignore` alone routes
    NL. That is the price of "alphanumeric on both sides", on the side the
    module docs choose: an NL misroute keeps both legs' candidates, an
    identifier misroute of a real sentence costs 4x.
    """
    for tok in t.split():
        cs = list(tok)
        i = 0
        while i < len(cs):
            if cs[i] != ".":
                i += 1
                continue
            start = i
            while i < len(cs) and cs[i] == ".":
                i += 1
            run = i - start
            has_after = i < len(cs) and cs[i].isalnum()
            left = 0
            j = start - 1
            while j >= 0 and cs[j].isalnum():
                left += 1
                j -= 1
            # A single dot needs a NAME on its left (>=2) so `e.g.` does not
            # count; a run needs one char, because `0..10` has a digit on each
            # side and that is enough to call it a range.
            sep = has_after and (left >= 2 if run == 1 else left >= 1)
            if sep:
                return True
    return False


def nl_deep_enough(n_chunks: int, union_cap: int) -> bool:
    """Chunk count at and above which an NL query takes the deep configuration.

    `2 * cap`, where `cap` is the union cap the deep route will ACTUALLY use
    (UNION_CAP_NL_LARGE = 40 unless `--union-cap` says otherwise), so the
    shipped threshold is 80. The invariant belongs to the measured arm, not to
    the shallow cap: at depth 40 the static leg can fill the whole union by
    itself, and a corpus barely larger than that union is where the widened
    draw was measured to rank WORSE.

    **Measured (`bench/depth-gate/`)**: explicit `--static-depth 40
    --union-cap 40` on CoREB gave found@10 112/120 vs 103, McNemar +9/-0,
    p = 0.0039, every recovery from the E0-named misses, zero churn. The SAME
    flags on the probe (~50 chunks) gave 44/48 vs 45: `deploy.sh` and
    `bundle.min.js` fell out. Depth right, unconditional application wrong --
    this threshold is the conditional that keeps both.

    What the probe loss is NOT: BM25 displacement. The NL route sets
    bm25_quota = 0, so the leg a "leaves the other leg room" story protects is
    not running at all, and the banked A2 arm agrees (`--bm25-quota 10` on the
    shipped route measured CoREB 112 vs 112). The justification is the probe's
    44 vs 45.
    """
    return n_chunks >= 2 * union_cap


def plan_with(
    query: str, *, fast: bool = False, overrides: Overrides | None = None, n_chunks: int
) -> Plan:
    """The router, plus explicit overrides that win over the shape test.

    With `Overrides()` this is identical to the pre-flag behaviour (the
    default-identity contract).

    `n_chunks` is the REAL chunk count from pass 2, not the pass-1 byte
    projection: the threshold is a recall decision, so it must use the quantity
    the static leg actually ranks. Callers that have not chunked yet (the
    census/budget gate, which needs only the shape-INDEPENDENT knobs) do not
    call this function.
    """
    ov = overrides or Overrides()
    ident = identifierish(query)
    # Decide `deep` against the cap the deep route WILL use, never the shallow
    # one. Deciding against UNION_CAP (28) set the threshold at 56 while the
    # route went on to select depth 40 + cap 40, so a 56-79 chunk corpus drew
    # depth 40 into a 40-slot union -- the configuration the probe measured as
    # harmful (44/48 at ~50 chunks). That band now runs depth 25 / cap 28.
    cap_for_threshold = (
        ov.union_cap if ov.union_cap is not None else UNION_CAP_NL_LARGE
    )
    deep = not ident and nl_deep_enough(n_chunks, cap_for_threshold)
    # The widened route carries its OWN cap. An explicit --union-cap still
    # wins, because it is the user's decision.
    union_cap = (
        ov.union_cap
        if ov.union_cap is not None
        else (UNION_CAP_NL_LARGE if deep else UNION_CAP)
    )
    if ov.static_depth is not None:
        static_depth = ov.static_depth
    elif ident:
        static_depth = DEPTH_IDENT
    elif deep:
        static_depth = DEPTH_NL_LARGE
    else:
        static_depth = DEPTH_NL
    bm25_quota = (
        ov.bm25_quota if ov.bm25_quota is not None else (QUOTA_IDENT if ident else QUOTA_NL)
    )
    return Plan(
        static_depth=static_depth,
        bm25_quota=bm25_quota,
        union_cap=union_cap,
        rerank=not fast,
        ident=ident,
        deep=deep,
    )


#: The three fates of the transient lexical leg on a run.
RAN = "ran"
SKIPPED = "skipped"
EMPTY_QUERY = "empty_query"
LEXICAL_STATES: tuple[str, ...] = (RAN, SKIPPED, EMPTY_QUERY)


def lexical_state(plan: Plan, fts_q: str) -> str:
    """The one place the three-way lexical verdict is decided.

    `legs.lexical` / `bm25` are null in all three states, so a caller reading
    null alone cannot tell "the leg never looked" from "it looked and missed".
    This value is that discriminator and is always emitted.

    Order matters: a quota of 0 means the leg was never consulted, whatever the
    query would have tokenized to.
    """
    if plan.bm25_quota == 0:
        return SKIPPED
    if not fts_q:
        return EMPTY_QUERY
    return RAN
