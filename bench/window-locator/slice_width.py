#!/usr/bin/env python3
"""Slice WIDTH: the "just make the slice wider" hypothesis, and the conditional rule.

PART 1 asks the user's question directly: is the fix simply a wider top-slice?
`slice_words(body, N)` is the shipped unit (src/quick/mod.rs), so S110..S400 are
one text per chunk at the exact shipped shape — same number of hs1 pairs, same
cost. Nothing is picked, nothing is windowed.

PART 2 asks the deployable question: window ONLY the chunks long enough to need
it, with a word floor so short chunks are never shredded. This is the rule the
MaxSim lane's post-hoc arms implied but never measured:
    words <= width          -> whole chunk, ONE pair (identical to the slice)
    words  > width          -> windows of `span` tokens, stride span//2,
                               hs1 scores every window, keep the max
    words <= WORD_FLOOR     -> never windowed (the idx13 shredding guard)

PART 3 is a CEILING, not a proposal: max over the wide-slice score and the best
window score for long chunks. It costs ~2x judging on those chunks and exists
only so the reader can see how much headroom the conditional rule leaves.

REUSE, never re-run: S110 == arm A, read from `arms.json` (`rank_A`).
"""
import bisect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SLICE = 110                 # src/quick/mod.rs SLICE_WORDS (today's default)
WORD_FLOOR = 40             # never window a chunk at or below this many words


def slice_words(body, n):
    """src/quick/mod.rs slice_words: first n whitespace words joined by ' '."""
    return " ".join(body.split()[:n])


def word_spans(body):
    """Char spans of the whitespace words (same split as `body.split()`)."""
    out, i, n = 0, 0, len(body)
    spans = []
    while i < n:
        while i < n and body[i].isspace():
            i += 1
        if i >= n:
            break
        s = i
        while i < n and not body[i].isspace():
            i += 1
        spans.append((s, i))
    return spans


def token_windows(body, span, stride, loc):
    """Fixed `span`-token windows at `stride`, snapped OUTWARD to word bounds.

    The text returned is what hs1 judges, so it must be whole words: a token
    span can end mid-word and handing hs1 half a token's characters would score
    differently from anything the shipped path produces.
    """
    words = word_spans(body)
    if not words:
        return [("", 0, 0)]
    _, offs = loc.encode_kept(body)
    if not offs:
        return [("", 0, 0)]
    if len(offs) <= span:
        return [(body[words[0][0]:words[-1][1]], 0, len(words))]
    starts = [w[0] for w in words]
    out = []
    t0 = 0
    while t0 < len(offs):
        t1 = min(t0 + span, len(offs))
        c0, c1 = offs[t0][0], offs[t1 - 1][1]
        w0 = max(bisect.bisect_right(starts, c0) - 1, 0)
        w1 = min(max(bisect.bisect_left(starts, c1), w0 + 1), len(words))
        out.append((body[words[w0][0]:words[w1 - 1][1]], w0, w1))
        if t1 >= len(offs):
            break
        t0 += stride
    return out


def plan_conditional(body, span, loc, word_floor=WORD_FLOOR):
    """The deployable rule. Returns (texts, record).

    `len(texts) == 1` means one pair — the shipped cost. More than one means
    this chunk is long enough that hs1 has to arbitrate between windows.
    """
    words = body.split()
    nw = len(words)
    if nw <= word_floor:
        return [slice_words(body, 10**9)], {"windowed": False, "reason": "floor",
                                           "n": 1, "words": nw}
    ntoks = len(loc.encode_kept(body)[0])
    if ntoks <= span:
        return [slice_words(body, 10**9)], {"windowed": False, "reason": "fits",
                                           "n": 1, "words": nw}
    wins = token_windows(body, span, span // 2, loc)
    return [w for w, _, _ in wins], {"windowed": True, "reason": "long",
                                    "n": len(wins), "words": nw,
                                    "spans": [(a, b) for _, a, b in wins]}


def order_of(scores):
    return list(np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable"))


def rank_of(order, cand_names, targets):
    for pos, j in enumerate(order, 1):
        if cand_names[j] in targets:
            return pos
    return None
