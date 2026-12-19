"""Table S7 and length matching. Arguments are scores.csv and groups.csv."""
import csv,json,sys
from collections import defaultdict
import numpy as np
scores=defaultdict(dict)
for row in csv.DictReader(open(sys.argv[1])):
    k=(row["dataset"],int(row["position"]))
    assert k not in scores[row["method"]]
    scores[row["method"]][k]=row
main,full,rank=[scores[k] for k in ("main","main_b2","rank")]
assert len(main)==1600 and main.keys()==full.keys()==rank.keys()
gap=[abs(int(main[k]["tokens"])-int(rank[k]["tokens"])) for k in main]
out={"rank_gap":dict(mean=float(np.mean(gap)),median=float(np.median(gap)),
                     p95=float(np.percentile(gap,95)),over50=sum(x>50 for x in gap),maximum=max(gap))}
groups=list(csv.DictReader(open(sys.argv[2])))
assert len(groups)==1200
for ds in ["hotpotqa","2wikimultihopqa","musique"]:
    part=[r for r in groups if r["dataset"]==ds]
    assert [int(r["position"]) for r in part]==list(range(1,401))
    bins=defaultdict(list)
    unseen=[]
    for r in part:
        k=(ds,int(r["position"]))
        d=float(main[k]["F1"])-float(full[k]["F1"])
        bins[int(r["component"])].append(d)
        assert r["dev_overlap"] in ("0","1")
        if r["dev_overlap"]=="0": unseen.append(d)
    x=np.array([[sum(bins[j]),len(bins[j])] for j in sorted(bins)])
    rng=np.random.default_rng(20261202)
    draws=[]
    for _ in range(100):
        totals=x[rng.integers(len(x),size=(100,len(x)))].sum(axis=1)
        draws.extend(totals[:,0]/totals[:,1])
    out[ds]=dict(overlap=400-len(unseen),shared=sum(len(g) for g in bins.values() if len(g)>1),
                 components=len(bins),largest=max(map(len,bins.values())),remaining=len(unseen),
                 remaining_delta=float(np.mean(unseen)),delta=float(x[:,0].sum()/400),
                 ci=np.percentile(draws,[2.5,97.5]).tolist())
print(json.dumps(out,indent=2))
