import csv, statistics as st
def load(f): return list(csv.DictReader(open(f), delimiter='\t'))
def metrics(rows):
    rk=[int(r['rank']) for r in rows]; n=len(rk)
    return dict(n=n,
        top1=sum(1 for x in rk if x==1), top3=sum(1 for x in rk if 0<x<=3),
        rec10=sum(1 for x in rk if 0<x<=10),
        mrr=sum((1.0/x if x else 0.0) for x in rk)/n)
for name in ['hs1','embedder']:
    rows=load(f'{name}-v2.tsv')
    for stratum in ['semantic','lexical','ALL']:
        sub = rows if stratum=='ALL' else [r for r in rows if r['stratum']==stratum]
        m=metrics(sub)
        print(f"{name:9s} {stratum:9s} n={m['n']:2d}  top1={m['top1']:2d}/{m['n']}  top3={m['top3']:2d}/{m['n']}  rec10={m['rec10']:2d}/{m['n']}  MRR={m['mrr']:.4f}")
    tot=[int(r['total_ms']) for r in rows]; ld=[int(r['judge_load_ms']) for r in rows]
    sc=[int(r['score_ms']) for r in rows]; rss=[int(r['rss_mb']) for r in rows]
    print(f"  latency median  total={st.median(tot):.0f}  judge_load={st.median(ld):.0f}  score_only={st.median(sc):.0f}  | max total={max(tot)}")
    print(f"  RSS MB median={st.median(rss):.0f} max={max(rss)} min={min(rss)}\n")
h={r['idx']:r for r in load('hs1-v2.tsv')}; e={r['idx']:r for r in load('embedder-v2.tsv')}
fix=[];brk=[]
for i in h:
    a=int(h[i]['rank']) or 99; b=int(e[i]['rank']) or 99
    if a<=3 and b>3: fix.append((i,h[i]['stratum'],f"f2llm {b}->hs1 {a}",h[i]['query'][:52]))
    if b<=3 and a>3: brk.append((i,h[i]['stratum'],f"f2llm {b}->hs1 {a}",h[i]['query'][:52]))
print(f"top3 flips (hs1 vs f2llm): {len(fix)} fixes / {len(brk)} breaks")
for f in sorted(fix,key=lambda x:int(x[0])): print("  FIX  ",*f)
for b in sorted(brk,key=lambda x:int(x[0])): print("  BREAK",*b)
