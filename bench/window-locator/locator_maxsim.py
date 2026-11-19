#!/usr/bin/env python3
"""Per-token MaxSim window locator over the SAME potion table — no new model.

WHY: `potion_static.PotionStatic.score_windows` mean-pools a whole window into
one vector, so a window containing ONE highly relevant line plus 105 words of
noise scores nearly the same as a uniformly irrelevant window. That is what
killed the B110 arm (`bench/window-locator-hs1/REPORT.md`): it recovered idx 40
and destroyed idx 42 by picking the wrong window of the 262-word boot chunk.

This locator keeps the same 16 MB table and the same tokenization, and replaces
the arithmetic with per-token late interaction:

    Q = normalize(table[q_ids])          [nq, 256]   query tokens
    D = normalize(table[d_ids])          [nd, 256]   chunk tokens
    S = Q @ D.T                          [nq, nd]
    score(span) = mean_i max_{j in span} S[i, j]      # MaxSim, span-restricted

`top5` variant: sort the per-query maxima descending and sum the best 5 — for a
long query whose weakest token has no match anywhere, a mean over ALL query
tokens is dominated by that noise token; the top-5 sum is not.

REFERENCE MATH (unchanged from potion_static.py, validated against ORT at
cosine 1.000000000): `add_special_tokens=False`, DROP unknown tokens, dequant
`(q - 126) * 0.04673713`, normalize with `norm + 1e-32`.

THE TOKENIZER TRAP: potion's `tokenizer.json` disables nothing by default, and
older exports bake in `truncation max_length=512`. `no_truncation()` and
`no_padding()` are called and ASSERTED (`truncation is None`,
`padding is None`), and `max_tokens_seen` is reported so the report can prove
no chunk was silently capped. `probe/corpus/logs/dmesg.log` is 1260 tokens —
well past 512 — so a baked-in cap would show up immediately.

WINDOW SETS — deliberately two families, and the difference is the experiment:

  * `word` windows: exactly the windows the B arms used (110w @ 0/55/110/165,
    220w @ 0/110/220). Scoring THESE isolates the PICKER: same candidate text,
    different selection rule. This is the fair D-vs-B comparison.
  * `token` windows: fixed 128/256-token spans at a 50% stride, mapped back to
    word boundaries for the text handed to hs1. This changes the window set as
    well, so it is a diagnostic, not the primary arm.
"""
import bisect
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

UNK_ID = 1  # WordPiece [UNK]; potion_static.py uses the same id


def word_spans(body):
    """Char spans of the whitespace words, in order. `body.split()` equivalent."""
    out, i, n = [], 0, len(body)
    while i < n:
        while i < n and body[i].isspace():
            i += 1
        if i >= n:
            break
        s = i
        while i < n and not body[i].isspace():
            i += 1
        out.append((s, i))
    return out


class MaxSimLocator:
    """Per-token late-interaction locator over the potion table.

    Borrows the dequantized table and the (untruncated) tokenizer from a
    `PotionStatic` instance — one artifact, two arithmetics.
    """

    def __init__(self, potion):
        if potion.tok.truncation is not None or potion.tok.padding is not None:
            raise ValueError(
                "potion tokenizer has truncation/padding set — every long chunk "
                "would be silently capped (the trap this probe exists to avoid)"
            )
        self.table = potion.table          # [vocab, 256] float32, dequantized
        self.tok = potion.tok
        self.dim = potion.table.shape[1]
        self.max_tokens_seen = 0
        self.max_tokens_where = None

    # ---- tokenization ---------------------------------------------------
    def encode_kept(self, text):
        """(ids, offsets) with unknown tokens DROPPED, offsets kept aligned.

        Dropping before the matrix build (rather than masking afterwards) is
        what model2vec's reference does; an unk row in the table is a real row
        of garbage values and would score as if it meant something.
        """
        e = self.tok.encode(text, add_special_tokens=False)
        ids = np.asarray(e.ids, dtype=np.int64)
        keep = ids != UNK_ID
        return ids[keep], [o for o, k in zip(e.offsets, keep) if k]

    def _matrix(self, text, label=""):
        ids, offs = self.encode_kept(text)
        n = len(ids)
        if n > self.max_tokens_seen:
            self.max_tokens_seen, self.max_tokens_where = n, label
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32), offs
        m = self.table[ids].astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True) + np.float32(1e-32)
        return m / norms, offs

    # ---- window sets ----------------------------------------------------
    def word_windows(self, body, width, offsets):
        """The B arms' windows: `width` words at each offset, word-aligned.

        Returns [(text, word_start, word_end)] where the span is half-open in
        WHITESPACE-WORD indices — the same coordinates `slice_words` uses.
        """
        words = word_spans(body)
        if not words:
            return [("", 0, 0)]
        if len(words) <= width:
            return [(body[words[0][0]:words[-1][1]], 0, len(words))]
        out = []
        for off in offsets:
            if off >= len(words):
                break
            a, b = words[off][0], words[min(off + width, len(words)) - 1][1]
            out.append((body[a:b], off, min(off + width, len(words))))
        return out

    def token_windows(self, body, span, stride):
        """Fixed `span`-token windows at `stride`, snapped to word boundaries.

        The text returned is what hs1 judges, so it must be word-aligned: a
        token span can end mid-word, and handing hs1 half a token's characters
        would score differently from any shipped path.
        """
        words = word_spans(body)
        if not words:
            return [("", 0, 0)]
        _, offs = self.encode_kept(body)
        if len(offs) <= span:
            return [(body[words[0][0]:words[-1][1]], 0, len(words))]
        starts = [o[0] for o in words]
        out = []
        for t0 in range(0, len(offs), stride):
            t1 = min(t0 + span, len(offs))
            c0, c1 = offs[t0][0], offs[t1 - 1][1]
            # snap outward to whole words
            w0 = bisect.bisect_right(starts, c0) - 1
            w1 = bisect.bisect_left(starts, c1)
            w0, w1 = max(w0, 0), min(max(w1, w0 + 1), len(words))
            out.append((body[words[w0][0]:words[w1 - 1][1]], w0, w1))
            if t1 >= len(offs):
                break
        return out

    # ---- scoring --------------------------------------------------------
    @staticmethod
    def score_spans(Q, D, spans, rule="mean"):
        """MaxSim per span. `spans` are (token_lo, token_hi) half-open.

        Q [nq,d] and D [nd,d] are row-normalized, so S = Q@D.T is a cosine
        matrix and `max` over a span is that query token's BEST match inside
        the window — no averaging of unrelated text into the score.
        """
        if len(Q) == 0 or len(D) == 0:
            return np.full(len(spans), -np.inf, dtype=np.float64)
        S = Q @ D.T                      # [nq, nd]
        out = np.empty(len(spans), dtype=np.float64)
        for k, (lo, hi) in enumerate(spans):
            if hi <= lo:
                out[k] = -np.inf
                continue
            per_q = S[:, lo:hi].max(axis=1)          # best match per query token
            if rule == "mean":
                out[k] = float(per_q.mean())
            elif rule == "top5":
                k5 = min(5, per_q.shape[0])
                out[k] = float(np.sort(per_q)[-k5:].sum())
            else:
                raise ValueError(f"unknown rule {rule!r}")
        return out

    def pick(self, query, body, kind, width, offsets=(0,), stride=None,
             rule="mean", label=""):
        """Choose one window. Returns a record with the winning text + offset."""
        Q, _ = self._matrix(query, f"q:{label}")
        D, offs = self._matrix(body, f"d:{label}")
        if kind == "word":
            wins = self.word_windows(body, width, offsets)
        else:
            wins = self.token_windows(body, width, stride or width)
        # Map each word-window to its token span via the token offsets.
        starts = [o[0] for o in offs]
        spans = []
        for _, w0, w1 in wins:
            if not offs:
                spans.append((0, 0))
                continue
            lo = bisect.bisect_left(starts, _word_char(body, w0))
            hi = bisect.bisect_left(starts, _word_char_end(body, w1))
            spans.append((lo, max(hi, lo + 1 if len(offs) and lo < len(offs) else lo)))
        scores = self.score_spans(Q, D, spans, rule=rule)
        best = int(np.argmax(scores)) if len(scores) else 0
        text, w0, w1 = wins[best]
        return {
            "window_index": best,
            "word_offset": w0,
            "word_end": w1,
            "n_windows": len(wins),
            "score": float(scores[best]) if len(scores) else float("nan"),
            "scores": [float(x) for x in scores],
            "text": text,
            "span": spans[best] if spans else (0, 0),
        }


def _word_char(body, w_idx):
    ws = word_spans(body)
    return ws[min(w_idx, len(ws) - 1)][0] if ws else 0


def _word_char_end(body, w_idx):
    ws = word_spans(body)
    if not ws:
        return 0
    return ws[min(w_idx, len(ws)) - 1][1] if w_idx > 0 else 0
