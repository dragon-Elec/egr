#!/usr/bin/env python
"""Per-query old-vs-fixed rank diffs for cosqa/csn_py/probe, plus old-vs-f2llm
and fixed-vs-f2llm head-to-heads. Prints everything needed for RE-FIXED.md.
"""
import json

R = "/media/ray/data/maintainance/basic-RE/egr/bench/ettin-reranker/results/eval-gate"


def ranks(name):
    r = json.load(open(f"{R}/{name}"))
    out = []
    for rec in r:
        if "pool_a" in rec:
            pa = rec["pool_a"]
            out.append(None if (isinstance(pa, dict) and pa.get("rel_absent")) else
                       (pa if isinstance(pa, int) else pa.get("rank")))
        else:
            out.append(rec.get("best_rank"))
    return out


for ds in ("cosqa", "csn_py"):
    old = ranks(f"ranks_e17_{ds}.json")
    fix = ranks(f"ranks_e17_{ds}_fixed.json")
    f2 = ranks(f"ranks_f2llm_{ds}.json")
    q = [x["query"] for x in json.load(open(f"{R}/ranks_e17_{ds}.json"))]
    print(f"\n=== {ds} pool_a: rank changes old->fixed ===")
    ch = 0
    for i, (o, f) in enumerate(zip(old, fix)):
        if o != f:
            ch += 1
            print(f"  idx{i:3d} {str(o):>4}->{str(f):>4} (f2llm={f2[i]}) | {q[i][:55]}")
    print(f"  {ch} rank changes")
    # top1/top3 transitions
    def t1(x): return x is not None and x <= 1
    def t3(x): return x is not None and x <= 3
    print(f"  top1 flips: old->fixed gain {sum(1 for o,f in zip(old,fix) if not t1(o) and t1(f))}, loss {sum(1 for o,f in zip(old,fix) if t1(o) and not t1(f))}")
    print(f"  top3 flips: old->fixed gain {sum(1 for o,f in zip(old,fix) if not t3(o) and t3(f))}, loss {sum(1 for o,f in zip(old,fix) if t3(o) and not t3(f))}")
    # rec@10
    r10o = sum(1 for x in old if x is not None and x <= 10)
    r10f = sum(1 for x in fix if x is not None and x <= 10)
    print(f"  rec@10 count old={r10o} fixed={r10f}")

print("\n=== probe: rank changes old->fixed ===")
old = ranks("ranks_e17_probe.json")
fix = ranks("ranks_e17_probe_fixed.json")
f2 = ranks("ranks_f2llm_probe.json")
q = [x["query"] for x in json.load(open(f"{R}/ranks_e17_probe.json"))]
ch = 0
for i, (o, f) in enumerate(zip(old, fix)):
    if o != f:
        ch += 1
        print(f"  idx{i:2d} {str(o):>4}->{str(f):>4} (f2llm={f2[i]}) | {q[i][:55]}")
print(f"  {ch} rank changes")


def t3(x): return x is not None and x <= 3
def t1(x): return x is not None and x <= 1
print(f"  probe top1: old {sum(1 for x in old if t1(x))}/48 -> fixed {sum(1 for x in fix if t1(x))}/48")
print(f"  probe top3: old {sum(1 for x in old if t3(x))}/48 -> fixed {sum(1 for x in fix if t3(x))}/48")
print(f"  probe top3 flips: gain {sum(1 for o,f in zip(old,fix) if not t3(o) and t3(f))}, loss {sum(1 for o,f in zip(old,fix) if t3(o) and not t3(f))}")
print(f"  probe h2h vs f2llm: OLD fixes {sum(1 for a,b in zip(f2,old) if a and a>3 and b and b<=3)} breaks {sum(1 for a,b in zip(f2,old) if b and b>3 and a and a<=3)}")
print(f"  probe h2h vs f2llm: FIX fixes {sum(1 for a,b in zip(f2,fix) if a and a>3 and b and b<=3)} breaks {sum(1 for a,b in zip(f2,fix) if b and b>3 and a and a<=3)}")
