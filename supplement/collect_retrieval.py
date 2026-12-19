"""Check local answer logs, export numeric paired rows for Table S8."""
import csv,json,sys
from pathlib import Path
from check_score import score,records
folder=Path(sys.argv[1])
data=list(records(next(Path("01_Recombined_Datasets").glob("test*"))))
assert len(set(r["id"] for r in data))==len(data)==1600
order={uid:i for i,uid in enumerate(sorted(r["id"] for r in data))}
w=csv.writer(sys.stdout,lineterminator="\n")
w.writerow(["dataset","position","order","retrieved","corpus","b2_em","b2_f1","b2_tokens","brace_em","brace_f1","brace_tokens"])
for ds in ["hotpotqa","2wikimultihopqa","musique"]:
    rows=[r for r in data if r["dataset"]==ds]
    a,b=[list(records(folder/f"{tag}_{ds}.jsonl")) for tag in ["pool","extension"]]
    assert len(a)==50 and len(b)==350 and len(rows)==400
    for i,(q,r) in enumerate(zip(rows,a+b),1):
        assert q["id"]==r["id"]
        row=[ds,i,order[r["id"]],int(r["hit"]),r["N"]]
        for k in ["b2","brace"]:
            x=r[k]
            em,f1=score(x["prediction"],q["answers"])
            assert abs(x["em"]-em)<1e-6 and abs(x["f1"]-f1)<1e-6
            row.extend([em,x["f1"],x["context_tokens"]])
        w.writerow(row)
