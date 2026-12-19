"""Check fresh outputs without substituting published scores for missing predictions."""
import json
from pathlib import Path
from brace_rag.evaluation import evaluate_prediction

V = Path("verification")


def rows(path, count):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    if len(data) != count:
        raise ValueError(f"{path}: expected {count} rows, found {len(data)}")
    return data


def verify(path, expected_ids):
    data = rows(path, len(expected_ids))
    if [r["id"] for r in data] != expected_ids:
        raise ValueError(f"Question order or IDs differ in {path}")
    for row in data:
        score = evaluate_prediction(row["prediction"], row["gold_answers"])
        if not all(abs(score[k] - row[k]) < 1e-4 for k in ("em", "f1")):
            raise ValueError(f"Score mismatch in {path}")
    return sum(r["f1"] for r in data) / len(data)


def main():
    d = Path("01_Recombined_Datasets")
    test = rows(d / "test_1600_benchmark.jsonl", 1600)
    scores = {}
    timing = rows(V / "profile.jsonl", 80)
    pairs = set()
    for ds in ("hotpotqa", "2wikimultihopqa", "musique", "triviaqa"):
        ids = [r["id"] for r in test if r["dataset"] == ds]
        if len(set(ids)) != 400:
            raise ValueError(ds)
        pairs.update((i, m) for i in ids[:10] for m in ("BRACE", "B2"))
        for method in ("BRACE_RAG", "B2_FullTopK", "B10_EntityGraphTopK"):
            scores[f"{ds}/{method}"] = verify(V / f"main_{method}_{ds}.jsonl", ids)
        for method in ("fixed", "rank", "order"):
            scores[f"{ds}/{method}"] = verify(V / f"control_{method}_{ds}.jsonl", ids[:100])
    if {(x["id"], x["method"]) for x in timing} != pairs:
        raise ValueError("Incomplete timing pairs")
    ids = [r["id"] for r in rows(d / "noise_stress_subset.jsonl", 200)]
    for cap in (6, 10, 15, 20):
        for method in ("BRACE_RAG", "Full_Pool_RAG", "Cross_Chunk_Top4"):
            key = f"stress_STRESS_K{cap}_{method}_musique200"
            scores[key] = verify(V / f"{key}.jsonl", ids)
    (V / "fresh_f1.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("Fresh predictions rescored. Historical answer strings are unavailable for comparison.")


if __name__ == "__main__":
    main()
