import csv, sys, statistics as st
def load(f):
    return list(csv.DictReader(open(f), delimiter='\t'))
def metrics(rows):
    rk=[int(r['rank']) for r in rows]; n=len(rk)
    return dict(n=n, top1=sum(1 for x in rk if x==1), top3=sum(1 for x in rk if 0<x<=3),
        rec10=sum(1 for x in rk if 0<x<=10), mrr=sum((1.0/x if x else 0.0) for x in rk)/n)
for f,label in [(a.split('=')[0], a.split('=')[1]) for a in sys.argv[1:]]:
    rows=load(f)
    m=metrics(rows)
    tot=[int(r['total_ms']) for r in rows]; sc=[int(r['score_ms']) for r in rows]
    ld=[int(r['judge_load_ms']) for r in rows]; rss=[int(r['rss_mb']) for r in rows]
    trunc=[r['truncated'] for r in rows]
    print(f"{label:22s} n={m['n']} top1={m['top1']:2d}/{m['n']} top3={m['top3']:2d}/{m['n']} "
          f"rec10={m['rec10']:2d}/{m['n']} MRR={m['mrr']:.4f}")
    print(f"{'':22s} median total={st.median(tot):.0f} score={st.median(sc):.0f} load={st.median(ld):.0f} "
          f"rss={st.median(rss):.0f}MB max_total={max(tot)} max_rss={max(rss)} "
          f"truncated={sorted(set(trunc))}")
    # per-stratum
    for s in ['semantic','lexical']:
        sub=[r for r in rows if r['stratum']==s]; mm=metrics(sub)
        print(f"{'':22s}   {s:9s} top1={mm['top1']:2d}/{mm['n']} top3={mm['top3']:2d}/{mm['n']} rec10={mm['rec10']:2d}/{mm['n']} MRR={mm['mrr']:.4f}")
