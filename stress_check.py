import dataclasses
import hashlib
import json
from pathlib import Path
import numpy as np
import experiments.step4_run_main_and_ablations as m


def context(item, k, rebuild):
    p = item["record"]["passages"]
    q = item["record"]["question"]
    keep = [j for j, v in enumerate(p) if v.get("is_supporting")]
    keep = sorted(keep + [j for j, v in enumerate(p) if not v.get("is_supporting")][: k - len(keep)])
    ids = [j for j, u in enumerate(item["units"]) if u.doc_idx in keep]
    u = [
        dataclasses.replace(item["units"][j], unit_id=t, doc_idx=keep.index(item["units"][j].doc_idx))
        for t, j in enumerate(ids)
    ]
    s = item["dense_sims"][ids]
    l = m.compute_lexical_bm25_scores(q, u) if rebuild else item["lex_scores"][ids]
    a = m.compute_stage1_bridge_shortlist(q, u, s, l, shortlist_k=36)
    cp = m._mask_cross(item["full_unmasked_cross_probs"][ids], a)
    text = m.run_brace_rag_refinement(q, u, cp, s, l, item["unit_emb"][ids], *cfg).refined_context
    return hashlib.sha256(text.encode()).hexdigest()


cfg = m.load_calibrated_configs()
data = m.load_dataset_shard("stress", "musique_full20")
existing_path = Path("verification/stress_check.jsonl")
existing = (
    {(r["k"], r["id"]): r for r in map(json.loads, existing_path.read_text(encoding="utf-8").splitlines()) if r}
    if existing_path.exists()
    else {}
)

rows_out = []
for k in [6, 10, 15, 20]:
    v_files = list(Path("verification").glob(f"stress_STRESS_K{k}_BRACE*"))
    has_raw = bool(v_files) and (m.PRED_DIR / v_files[0].name).exists()
    if has_raw:
        p = v_files[0]
        old, new = [
            {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
            for path in [m.PRED_DIR / p.name, p]
        ]
    else:
        old = new = None
    checks = []
    for item in data:
        i = item["record"]["id"]
        a, b = [context(item, k, rebuild) for rebuild in (False, True)]
        if old is not None and new is not None:
            v = old[i]["prediction"] != new[i]["prediction"]
        else:
            ref = existing[(k, i)]
            assert ref["original"] == a and ref["corrected"] == b, (k, i)
            v = bool(ref["answer_changed"])
        checks.append([a != b, v, a == b and v])
        rows_out.append(dict(k=k, id=i, original=a, corrected=b, answer_changed=v))
    print(k, np.sum(checks, axis=0), "answer changes from", "predictions" if has_raw else "archived flags")

with existing_path.open("w", encoding="utf-8") as out:
    for row in rows_out:
        print(json.dumps(row), file=out)
