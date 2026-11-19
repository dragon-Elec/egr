import json, subprocess, sys, os
BIN="/tmp/opencode/egr-hs1-target/release/egr"; ROOT="/media/ray/data/maintainance/basic-RE/egr"
CORPUS=os.path.join(ROOT,"probe/corpus"); judge=sys.argv[1]
rows=[]
for line in open(os.path.join(ROOT,"probe/queries.tsv")):
    line=line.rstrip("\n")
    if not line.strip(): continue
    s,c,q,e=line.split("\t")
    rows.append((s,c,q,[a for a in e.split("|") if a]))
env=dict(os.environ); env.pop("ORT_DYLIB_PATH",None); env["EGR_NO_DAEMON"]="1"; env["EGR_QUIET"]="1"
out=f"/tmp/opencode/hs1-measure/{judge}-v2.tsv"
with open(out,"w") as fh:
    fh.write("idx\tstratum\trank\ttotal_ms\tjudge_load_ms\tscore_ms\trss_mb\tquery\texpected\n")
    for i,(s,c,q,alts) in enumerate(rows):
        p=subprocess.run(["/usr/bin/time","-f","%M %e"]+[BIN,"quick","--json",q,CORPUS,"--k","10","--judge",judge],
                         capture_output=True,text=True,env=env,timeout=300)
        assert p.returncode==0,(i,q,p.returncode,p.stderr[-300:])
        o=json.loads(p.stdout)
        paths=[r["path"].rsplit("/",1)[-1] for r in o["results"]]
        rank=min([paths.index(a)+1 for a in alts if a in paths], default=0)
        t=o["timings_ms"]; mem=p.stderr.strip().splitlines()[-1].split()[0]
        fh.write(f"{i}\t{s}\t{rank}\t{t['total']}\t{t['judge_load']}\t{t['rerank']-t['judge_load']}\t{int(mem)/1024:.0f}\t{q}\t{'|'.join(alts)}\n")
print("wrote",out)
