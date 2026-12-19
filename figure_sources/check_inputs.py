"""Verify all numerical figure inputs against a local BRACE_RAG checkout."""
from pathlib import Path
import json
import sys
from collections import Counter

root = Path(sys.argv[1]) / "verification" if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "verification"
data = json.loads(Path(__file__).with_name("data.json").read_text())
stats = json.loads((root / "stats.json").read_text())
diag = json.loads((root / "diagnostics.json").read_text())
expected = {
    "coverage": {k: [row[:2] for row in diag[k]] for k in ("hotpotqa", "2wikimultihopqa", "musique", "all")},
    "budget": stats["budget_curve"],
    "ablation": [row[3:6] for row in stats["ablation"]],
    "holm": stats["holm"],
    "grid": diag["grid"],
}
for key, val in expected.items():
    if data[key] != val:
        raise ValueError("Plot data differ from verification records: " + key)
    print(key, "OK")
pairs = {}
for line in (root / "profile.jsonl").read_text().splitlines():
    row = json.loads(line)
    pair = pairs.setdefault((row["ds"], row["id"]), {})
    if row["method"] in pair or row["method"] not in ("B2", "BRACE"):
        raise ValueError("Invalid timing pair")
    pair[row["method"]] = row["total"]
times = Counter((ds, v["B2"], v["BRACE"]) for (ds, _), v in pairs.items())
if len(pairs) != 40 or times != Counter(map(tuple, data["timing_ms"])):
    raise ValueError("Timing data differ from verification records")
print("timing_ms OK (40 pairs)")

def case(pattern):
    return next(json.loads(line) for line in next(root.glob(pattern)).read_text().splitlines() if json.loads(line)['id']=='musique_2hop__53433_59035')
if (root/'main_BRACE_RAG_musique.jsonl').exists():
    b=case('main_B2*musique.jsonl')
    a=case('main_BRACE_RAG_musique.jsonl')
    assert (b['prediction'],b['context_tokens'])==('6 February 1840',2143)
    assert (a['prediction'],a['context_tokens'])==('no_date_given',444)
    if (root/'provenance.jsonl').exists():
        t=case('provenance.jsonl')
        assert t['gold']==[4,10] and t['budget']==443 and len(t['selected'])==8 and {u[0] for u in t['selected']}=={2,4,6,9}
else:
    trace=json.loads(Path(__file__).with_name('trace.json').read_text())
    assert trace==dict(support=[4,10],retained=[2,4,6,9],budget=443,units=8,full_tokens=2143,rendered_tokens=444)
print('MuSiQue case OK')
import subprocess
supp=root.parent/'supplement'
if (root.parent/'compare.py').exists():supp=root.parent
if (supp/'compare.py').exists():
    assert json.loads(subprocess.check_output([sys.executable,str(supp/'compare.py')]))==json.loads(Path(__file__).with_name('comparisons.json').read_text())
    print('Paired comparisons OK')
