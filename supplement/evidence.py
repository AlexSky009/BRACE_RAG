"""Derive sentence support coordinates locally from pinned dataset annotations."""
import os,json,sys,re,collections
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
sys.path.insert(0,str(Path('02_BRACE_RAG_Source_Code').resolve()))
from brace_rag.discourse_graph import split_into_sentences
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


test=load(Path('01_Recombined_Datasets'),'test*.jsonl')
meta=load(Path('03_Experimental_Outputs/feature_shards'),'test_*meta.jsonl')
prov=load(Path('verification'),'provenance.jsonl')
gold={}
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
            gold[key]=sorted(expected)
            stats["mapped_passages"] += int(row["complete"])
            stats["all_sentences"] += int(expected <= selected)
            assert not expected <= selected or row["complete"]
    assert stats["n"] == stats["mappable"] == 400
assert len(gold)==800
Path(sys.argv[1]).write_text(json.dumps(gold))
