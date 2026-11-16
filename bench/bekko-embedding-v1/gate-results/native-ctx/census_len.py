#!/usr/bin/env python
"""Token-length census for the bekko gate corpora, with bekko's OWN tokenizer.

Answers the sizing question BEFORE any heavy compute: how much of CoREB v2603
(T2C docs), the T2C queries, and the Pool-A strata actually exceed the gate's
MAX_TOK=2048? If <5% of docs cross 2048 the truncation explanation for bekko's
CoREB loss is weak by construction.

No model session: tokenizer only (cheap, no OOM risk).
Usage: census_len.py
"""
import json
import os
import statistics

from tokenizers import Tokenizer

EGR = "/media/ray/data/maintainance/basic-RE/egr"
HERE = os.path.dirname(os.path.abspath(__file__))
GATE = f"{EGR}/bench/bekko-embedding-v1/gate-results"


def pct(xs, q):
    if not xs:
        return 0
    s = sorted(xs)
    i = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[i]


def report(label, lens):
    n = len(lens)
    gt2048 = sum(1 for x in lens if x > 2048)
    gt3000 = sum(1 for x in lens if x > 3000)
    gt4096 = sum(1 for x in lens if x > 4096)
    gt8192 = sum(1 for x in lens if x > 8192)
    print(f"\n## {label}  (n={n})")
    print(f"  p50={pct(lens,.50)} p75={pct(lens,.75)} p90={pct(lens,.90)} "
          f"p95={pct(lens,.95)} p99={pct(lens,.99)} max={max(lens)} mean={statistics.mean(lens):.0f}")
    print(f"  >2048: {gt2048} ({100.0*gt2048/n:.2f}%)   >3000: {gt3000} ({100.0*gt3000/n:.2f}%)"
          f"   >4096: {gt4096} ({100.0*gt4096/n:.2f}%)   >8192: {gt8192} ({100.0*gt8192/n:.2f}%)")
    print(f"  total tokens={sum(lens)}  tokens lost to 2048 truncation="
          f"{sum(max(0, x-2048) for x in lens)} "
          f"({100.0*sum(max(0,x-2048) for x in lens)/sum(lens):.2f}% of all tokens)")
    return {"n": n, "p50": pct(lens, .50), "p75": pct(lens, .75), "p90": pct(lens, .90),
            "p95": pct(lens, .95), "p99": pct(lens, .99), "max": max(lens),
            "mean": round(statistics.mean(lens), 1),
            "gt2048": gt2048, "gt2048_frac": round(gt2048 / n, 4),
            "gt3000": gt3000, "gt3000_frac": round(gt3000 / n, 4),
            "gt4096": gt4096, "gt8192": gt8192,
            "tokens_total": sum(lens),
            "tokens_truncated_at_2048": sum(max(0, x - 2048) for x in lens)}


def main():
    tok = Tokenizer.from_file(f"{EGR}/models/bekko-a25m/tokenizer.json")
    print(f"tokenizer: {EGR}/models/bekko-a25m/tokenizer.json  vocab={tok.get_vocab_size()}")
    out = {}

    d = json.load(open(f"{GATE}/coreb_v2603.json"))
    # ceremony for bekko docs/queries is the identity, so raw text is what is fed
    doc_lens = [len(tok.encode(c["code"]).ids) for c in d["corpus"]]
    q_lens = [len(tok.encode(q["query"]).ids) for q in d["queries"]]
    out["coreb_docs"] = report("CoREB v2603 corpus docs (bekko ceremony: identity)", doc_lens)
    out["coreb_queries"] = report("CoREB v2603 T2C queries", q_lens)

    # per-subtype doc length is not a thing (docs are shared); report query lengths
    by_type = {}
    for q in d["queries"]:
        by_type.setdefault(q["sub_query_type"], []).append(len(tok.encode(q["query"]).ids))
    print("\n  query length by sub_query_type:")
    for t, v in sorted(by_type.items()):
        print(f"    {t:24s} n={len(v):4d} p50={pct(v,.50):4d} max={max(v):4d}")

    # Pool-A strata
    for ds, paths in (
        ("cosqa", (f"{EGR}/bench/data/subset_cosqa.json",)),
        ("soqa", (f"{GATE}/subset_soqa.json",)),
    ):
        subset = json.load(open(paths[0]))
        lens = [len(tok.encode(r["text"]).ids) for r in subset]
        out[f"{ds}_docs"] = report(f"{ds} Pool-A subset docs", lens)

    # probe: 110-word slices, exactly as run_bigate.py builds them
    chunks = json.load(open(f"{EGR}/bench/ettin-reranker/results/eval-gate/probe_chunks.json"))
    lens = [len(tok.encode(" ".join(c["body"].split()[:110])).ids) for c in chunks]
    out["probe_docs"] = report("probe docs (110-word slices, as run_bigate.py)", lens)

    json.dump(out, open(f"{HERE}/census_len.json", "w"), indent=1)
    print(f"\nwrote {HERE}/census_len.json")


if __name__ == "__main__":
    main()
