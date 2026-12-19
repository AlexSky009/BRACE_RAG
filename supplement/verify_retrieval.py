"""Rebuild the three indexes from local splits and check top-ten recall."""
import csv,json,re,sys
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
def fmt(p):
    title=str(p.get("title") or "Passage 1").strip()
    body=" ".join(str(s).strip() for s in p["sentences"] if str(s).strip()) if p.get("sentences") else str(p.get("text") or p.get("paragraph_text") or "").strip()
    return "["+title+"] "+re.sub(r"\s+"," ",body)
def tokens(s):return re.findall("[a-z0-9]+",s.lower()) or ["_"]
t=[json.loads(x) for x in next(Path(sys.argv[1]).glob("test*.jsonl")).read_text().splitlines()]
s={(r["dataset"],int(r["position"])):r for r in csv.DictReader(open(sys.argv[2]))}
assert len(s)==1200
for d in ["hotpotqa","2wikimultihopqa","musique"]:
    rows=[a for a in t if a["dataset"]==d]
    docs=sorted({fmt(p) for r in rows for p in r["passages"]})
    b=BM25Okapi(list(map(tokens,docs)),k1=1.5,b=0.75)
    hits=[]
    for i,r in enumerate(rows,1):
        got={docs[j] for j in np.argsort(-b.get_scores(tokens(r["question"])),kind="stable")[:10]}
        gold={fmt(p) for p in r["passages"] if p["is_supporting"]}
        flag=gold<=got
        assert gold and flag==int(s[d,i]["retrieved"]) and len(docs)==int(s[d,i]["corpus"])
        hits.append(flag)
    assert len(hits)==400
    print(d,len(docs),sum(hits))
