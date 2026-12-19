"""Paired BM25 and preconstructed comparisons. No raw text or model needed."""
import csv,sys,json
import numpy as np
def key(row):
    return row["dataset"],int(row["position"])
pairs=list(csv.DictReader(open(sys.argv[1])))
base={(key(r),r["method"]):r for r in csv.DictReader(open(sys.argv[2]))}
names=["hotpotqa","2wikimultihopqa","musique"]
assert len(pairs)==len(set(int(r["order"]) for r in pairs))==1200
assert set(map(key,pairs))=={(ds,i) for ds in names for i in range(1,401)}
for r in pairs:
    idx=key(r)
    assert r["order"]==base[idx,"main"]["order"] and r["retrieved"] in ("0","1")
    for m in ("b2","brace"):
        assert 0<=float(r[m+"_f1"])<=100 and int(r[m+"_tokens"])>0
        if idx[1]<=50:
            b=base[idx,m]
            assert all(float(r[m+"_"+k.lower()])==float(b[k]) for k in ("EM","F1","tokens"))
            assert r["retrieved"]==b["retrieved"] and r["corpus"]==b["corpus"]
def boot(x):
    rng=np.random.default_rng(20261202)
    means=np.concatenate([rng.choice(x,(500,len(x))).mean(1) for _ in range(20)])
    return [float(x.mean()),*np.percentile(means,[2.5,97.5]).tolist()]
def summarise(rows):
    rows=sorted(rows,key=lambda r:int(r["order"]))
    def col(k):return np.array([float(r[k]) for r in rows])
    x=col("brace_f1")-col("b2_f1")
    y=np.array([float(base[key(r),"main"]["F1"])-float(base[key(r),"main_b2"]["F1"]) for r in rows])
    out=dict(n=len(rows),hits=int(col("retrieved").sum()))
    for m in ["b2","brace"]:
        for f in ["tokens","em","f1"]:
            k=m+"_"+f
            out[k]=float(col(k).mean())
    out.update(reduction=100*(1-out["brace_tokens"]/out["b2_tokens"]),
               delta=boot(x),prepared_delta=boot(y),change_in_delta=boot(x-y))
    return out
out={"all":summarise(pairs)}
for ds in names:
    out[ds]=summarise([r for r in pairs if r["dataset"]==ds])
for label,condition in [("pilot",lambda r:key(r)[1]<=50),("additional",lambda r:key(r)[1]>50),
                        ("complete",lambda r:int(r["retrieved"])),("incomplete",lambda r:not int(r["retrieved"]))]:
    out[label]=summarise([r for r in pairs if condition(r)])
# Preserve dataset quotas when accounting for linked questions in the combined estimate.
labels={key(r):int(r["component"]) for r in csv.DictReader(open(sys.argv[3]))}
assert labels.keys()==set(map(key,pairs))
rng=np.random.default_rng(20261202)
draws=np.zeros((10000,2))
for ds in names:
    bins={}
    for r in pairs:
        k=key(r)
        if k[0]!=ds: continue
        raw=float(r["brace_f1"])-float(r["b2_f1"])
        prepared=float(base[k,"main"]["F1"])-float(base[k,"main_b2"]["F1"])
        bins.setdefault(labels[k],[]).append([raw,raw-prepared,1])
    x=np.array([np.sum(bins[i],axis=0) for i in sorted(bins)])
    for j in range(0,10000,100):
        totals=x[rng.integers(len(x),size=(100,len(x)))].sum(axis=1)
        draws[j:j+100]+=totals[:,:2]/totals[:,2:]/len(names)
out["all"]["grouped_delta_ci"]=np.percentile(draws[:,0],[2.5,97.5]).tolist()
out["all"]["grouped_change_ci"]=np.percentile(draws[:,1],[2.5,97.5]).tolist()
print(json.dumps(out,indent=2))
