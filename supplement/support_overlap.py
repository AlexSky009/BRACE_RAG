"""Create anonymous Table S7 group labels from locally reconstructed data."""
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def rows(pattern):
    path,=root.glob(pattern)
    return [json.loads(x) for x in path.read_text().splitlines()]
def norm(s):
    return " ".join(s.lower().split())
def supports(r):
    result={(norm(p["title"]),norm(" ".join(p.get("sentences",[])) or p.get("text","")))
            for p in r["passages"] if p.get("is_supporting")}
    assert result and all(body for _,body in result)
    return result
dev,test=rows("dev*.jsonl"),rows("test*.jsonl")
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow(["dataset","position","dev_overlap","component"])
for ds in ["hotpotqa","2wikimultihopqa","musique"]:
    seen=set().union(*(supports(r) for r in dev if r["dataset"]==ds))
    sets=[supports(r) for r in test if r["dataset"]==ds]
    assert len(sets)==400
    labels=list(range(len(sets)))
    for i,s in enumerate(sets):
        for j in range(i):
            if s&sets[j] and labels[i]!=labels[j]:
                a,b=labels[i],labels[j]
                labels=[b if k==a else k for k in labels]
    for i,s in enumerate(sets):
        writer.writerow([ds,i+1,int(bool(s&seen)),labels[i]+1])
