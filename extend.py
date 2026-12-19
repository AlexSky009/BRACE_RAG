"""Run in the repository root inside a completed --decode run. Original datasets required."""

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path("02_BRACE_RAG_Source_Code").resolve()))
from brace_rag.discourse_graph import split_into_sentences
from brace_rag.evaluation import evaluate_prediction

D = Path("01_Recombined_Datasets")
V = Path("verification")



def load(folder, pat):
    out = {}
    for p in sorted(folder.glob(pat)):
        for line in p.read_text().splitlines():
            t = json.loads(line)
            assert t["id"] not in out
            out[t["id"]] = t
    assert out, pat
    return out


def raw(name, rev, part, cols):
    p = hf_hub_download(
        name,
        filename=part + "/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=rev,
    )
    return pq.read_table(p, columns=cols).to_pylist()


def boot(d):
    x = np.array([d[k] for k in sorted(d)])
    rng = np.random.default_rng(20261202)
    y = np.hstack([rng.choice(x, (500, len(x))).mean(1) for _ in range(20)])
    return [len(x), float(x.mean()), *np.percentile(y, [2.5, 97.5])]


if not __debug__:
    raise RuntimeError("Run with assertions enabled")

dev = load(D, "dev*.jsonl")
test = load(D, "test*.jsonl")
stress = load(D, "noise*.jsonl")


def norm(sub):
    return {re.sub(r"\W", "", r["question"].casefold()) for r in sub.values()}


assert (
    not norm(dev) & norm(test)
    and len(norm(test)) == len(test) == 1600
    and len(norm(dev)) == 400
)
assert len(stress) == 200 and stress.keys() <= test.keys()
prov = load(V, "provenance.jsonl")
C = load(V, "main_BRACE_RAG*jsonl")
B = load(V, "main_B2*jsonl")
assert prov.keys() == C.keys() == B.keys() == test.keys()
meta = load(Path("03_Experimental_Outputs/feature_shards"), "test_*meta.jsonl")
assert meta.keys() == test.keys()
res = {}
for i, t in test.items():
    assert all(t[key] == meta[i][key] for key in ("question", "answers", "passages"))
    assert all(t["answers"] == a[i]["gold_answers"] for a in [C, B])
    assert set(prov[i]["gold"]) == {
        j for j, p in enumerate(t["passages"]) if p["is_supporting"]
    }
    for a in (C, B):
        assert evaluate_prediction(a[i]["prediction"], t["answers"])["f1"] == a[i]["f1"]
res["main"] = boot({i: C[i]["f1"] - B[i]["f1"] for i in C})
res["token_reduction"] = 100 * (
    1
    - sum(r["context_tokens"] for r in C.values())
    / sum(r["context_tokens"] for r in B.values())
)
res["pool_counts"] = dict(
    collections.Counter(len(t["passages"]) for t in stress.values())
)
strict = [k for k, t in stress.items() if len(t["passages"]) == 20]
seq = []
for k in (6, 10, 15, 20):
    a = load(V, f"stress_STRESS_K{k}_BRACE*jsonl")
    b = load(V, f"stress_STRESS_K{k}_Full*jsonl")
    assert a.keys() == b.keys() == stress.keys()
    seq.append({i: a[i]["f1"] - b[i]["f1"] for i in strict})
    res[f"strict_{k}"] = boot(seq[-1])
res["strict_change"] = boot({i: seq[-1][i] - seq[-2][i] for i in strict})
tr = raw(
    "mandarjoshi/trivia_qa",
    "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
    "rc.wikipedia",
    ["question_id", "answer"],
)
tr = {"trivia_" + t["question_id"]: t["answer"] for t in tr}
full = {}
missing = 0
for i, t in test.items():
    if t["dataset"] != "triviaqa":
        continue
    a = tr[i]
    aliases = list(
        dict.fromkeys(
            [a["value"].strip()] + [u.strip() for u in a["aliases"] if u.strip()]
        )
    )
    assert aliases[:8] == t["answers"]
    body = " ".join(p["text"] for p in t["passages"]).lower()

    def hit(names, body=body):
        return any(len(s) >= 2 and s.lower() in body for s in names)

    assert hit(aliases)
    missing += not hit(t["answers"])
    full[i] = [evaluate_prediction(m[i]["prediction"], aliases)["f1"] for m in (C, B)]
res["alias_misses"] = missing
res["all_alias_means"] = np.mean(list(full.values()), 0).tolist()
res["all_alias_difference"] = boot({i: v[0] - v[1] for i, v in full.items()})
res["all_alias_pooled"] = boot(
    {i: full[i][0] - full[i][1] if i in full else C[i]["f1"] - B[i]["f1"] for i in C}
)
for prefix, source, rev, part in [
    (
        "hotpot",
        "hotpotqa/hotpot_qa",
        "1908d6afbbead072334abe2965f91bd2709910ab",
        "distractor",
    ),
    (
        "2wiki",
        "framolfese/2WikiMultihopQA",
        "fe713bfbd1afbca1a65246741a75890405d56a3a",
        "data",
    ),
]:
    data = raw(source, rev, part, ["id", "context", "supporting_facts"])
    stats = collections.Counter()
    for t in data:
        key = prefix + "_" + t["id"]
        if key not in test:
            continue
        stats["n"] += 1
        row = prov[key]
        stats["passages"] += int(row["complete"])
        units = meta[key]["units"]
        selected = set(map(tuple, row["selected"]))
        facts = t["supporting_facts"]
        assert len(facts["title"]) == len(facts["sent_id"]) > 0
        expected = set()
        valid = True
        for title, sid in zip(facts["title"], facts["sent_id"]):
            docs = [
                j
                for j, p in enumerate(test[key]["passages"])
                if p["title"] == title.strip()
            ]
            if len(docs) != 1 or t["context"]["title"].count(title) != 1:
                valid = False
                break
            j = docs[0]
            raw_sent = t["context"]["sentences"][t["context"]["title"].index(title)]
            if not (0 <= sid < len(raw_sent)) or not raw_sent[sid].strip():
                valid = False
                break
            all_units = []
            for z, s in enumerate(raw_sent):
                s = re.sub(r"\s+", " ", s.strip())
                if not s:
                    continue
                parts = split_into_sentences(s) if len(s.split()) > 85 else [s]
                if z == sid:
                    assert parts
                    expected.update((j, len(all_units) + u) for u in range(len(parts)))
                all_units.extend(parts)
            assert all_units == [u["raw_sentence"] for u in units if u["doc_idx"] == j]
        if valid:
            stats["mappable"] += 1
            stats["mapped_passages"] += int(row["complete"])
            stats["all_sentences"] += int(expected <= selected)
            assert not expected <= selected or row["complete"]
    assert stats["n"] == stats["mappable"] == 400
    res[prefix] = dict(stats)
ratios = np.array([t["ratio"][:5] for t in prov.values() if t["ratio"]])
assert len(ratios) == 200 and np.all(ratios[:, 0] == 1)
assert np.max(ratios[:, 1:3]) <= 1 + 1e-12
res["optimization"] = [
    int(ratios[:, 4].sum()),
    ratios[:, 1:3].mean(0).tolist(),
    (ratios[:, 1:3] >= 0.99).sum(0).tolist(),
    ratios[:, 1:3].max(0).tolist(),
]
(V / "extensions.json").write_text(json.dumps(res, indent=2) + "\n")
print(json.dumps(res, indent=2))
