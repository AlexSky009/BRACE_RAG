"""Recompute Tables S9 and S10 with Python and NumPy. Run beside the CSV files."""
import csv
from collections import Counter
import numpy as np

def read(name):
    with open(name, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def key(row):
    return row["dataset"], int(row["position"])

def changes(name, differences, n):
    assert len(differences) == n
    counts = Counter((v > 1e-9) - (v < -1e-9) for v in differences)
    print(name, n, counts[1], counts[0], counts[-1], round(sum(differences) / n, 5))

scores = read("scores.csv")
def series(method):
    rows = [r for r in scores if r["method"] == method]
    values = {key(r): float(r["F1"]) for r in rows}
    assert len(values) == len(rows) == 1600
    return values

main = series("main")
for method in ("main_b2", "rank"):
    control = series(method)
    changes(method, [main[i] - control[i] for i in main], 1600)
retrieval = read("retrieval.csv")
assert len(set(map(key, retrieval))) == len(retrieval) == 1200
for hit, n in [(None, 1200), ("1", 555), ("0", 645)]:
    changes("BM25 " + str(hit), [float(r["brace_f1"]) - float(r["b2_f1"])
            for r in retrieval if hit is None or r["retrieved"] == hit], n)

timing = read("timing.csv")
assert len(timing) == 160
for run in ("1", "2"):
    times = {}
    for method in ("B2", "BRACE"):
        # Input order follows the original question IDs within each run.
        rows = [r for r in timing if r["run"] == run and r["method"] == method]
        times[method] = {key(r): float(r["total_ms"]) for r in rows}
        assert len(times[method]) == len(rows) == 40
    ids = list(times["B2"])
    assert list(times["BRACE"]) == ids
    if run == "1":
        original_ids = ids
    assert ids == original_ids
    b, c = [np.array(list(times[m].values())) for m in ("B2", "BRACE")]
    delta = b - c
    samples = np.random.default_rng(20261202).choice(delta, (10000, 40))
    lo, hi = np.percentile(np.median(samples, axis=1), [2.5, 97.5])
    print("Run", run, sum(delta > 0), *[f"{v:.2f}" for v in
          (np.median(b), np.median(c), np.median(delta), lo, hi)])
