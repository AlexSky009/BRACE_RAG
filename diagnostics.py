import collections
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from brace_rag.evaluation import evaluate_prediction

D = Path("03_Experimental_Outputs/raw_predictions")
V = Path("verification")
CSV_PATH = V / "per_question_metrics.csv"
SUPP_SCORES = Path("supplement/scores.csv")


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def load_csv_series():
    by_series = {}
    with CSV_PATH.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_series.setdefault(r["series"], {})[r["id"]] = {
                "id": r["id"],
                "dataset": r["dataset"],
                "em": float(r["em"]),
                "f1": float(r["f1"]),
                "context_tokens": int(r["context_tokens"]),
            }
    return by_series


_CSV_CACHE = None


def indexed(pat, fallback_series):
    files = sorted(D.glob(pat))
    if files:
        return {v["id"]: v for p in files for v in rows(p)}
    global _CSV_CACHE
    if _CSV_CACHE is None:
        _CSV_CACHE = load_csv_series()
    return _CSV_CACHE[fallback_series]


c = indexed("main_BRACE_RAG*", "main_BRACE_RAG")
b = indexed("main_B2*", "main_B2")

if (V / "provenance.jsonl").exists():
    x = rows(V / "provenance.jsonl")
else:
    supp_main = {}
    with SUPP_SCORES.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "main":
                supp_main[(r["dataset"], int(r["position"]))] = r
    by_ds = {"hotpotqa": [], "2wikimultihopqa": [], "musique": [], "triviaqa": []}
    with CSV_PATH.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["series"] == "main_BRACE_RAG":
                by_ds[r["dataset"]].append(r)
    x = []
    for ds_name, ds_rows in by_ds.items():
        for pos, r in enumerate(ds_rows, 1):
            sr = supp_main[(ds_name, pos)]
            x.append(
                {
                    "id": r["id"],
                    "ds": ds_name,
                    "complete": bool(int(sr["sources"])) if ds_name != "triviaqa" else False,
                }
            )

info = {}
for ds in ["hotpotqa", "2wikimultihopqa", "musique", "all"]:
    a = [r for r in x if r["ds"] != "triviaqa" and (ds == "all" or r["ds"] == ds)]
    bins = []
    for key in [True, False]:
        ids = [r["id"] for r in a if r["complete"] == key]
        bins.append(
            [
                len(ids),
                sum(c[i]["em"] == 100 for i in ids),
                sum(b[i]["em"] == 100 for i in ids),
                float(np.mean([c[i]["f1"] for i in ids])),
                float(np.mean([b[i]["f1"] for i in ids])),
            ]
        )
    info[ds] = bins
print(info["all"])

plt.rcParams.update(
    {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
)
fig, (ax, g) = plt.subplots(1, 2, figsize=(7, 2.65), layout="constrained", width_ratios=[1.1, 1])
labels = ["HotpotQA", "2Wiki", "MuSiQue"]
for j, label in enumerate(labels):
    y = list(info.values())[j]
    k = y[0][0] / 4
    ax.barh(j, k, height=0.45, color="#006f73")
    ax.text(k - 2, j, f"{k:.2f}%", ha="right", va="center", color="white", fontsize=8)
    ax.barh(j, 100 - k, left=k, height=0.45, color="#e3e8eb")
ax.set_yticks(range(3), labels)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("All annotated passages covered (%)")
ax.set_title("(a)   Source coverage", weight="bold", loc="left")
ax.spines["left"].set_visible(False)

for j, values in enumerate(info["all"]):
    n, em, _, _, _ = values
    start = 0
    for i, v in enumerate([em, n - em]):
        g.barh(j, v / n * 100, left=start, height=0.42, color=["#006f73", "#d9e1e7"][i])
        g.text(start + v / n * 50, j, str(v), ha="center", va="center", color=["white", "#1a3046"][i])
        start += v / n * 100
g.set_yticks([0, 1], ["All sources", "Missing source"])
g.invert_yaxis()
g.set_xlim(0, 100)
g.set_title("(b)   Answer exact match", weight="bold", loc="left")
g.set_xlabel("Exact (teal) and other answers (%)")
g.spines["left"].set_visible(False)
fig.savefig(V / "sources.pdf")
plt.close(fig)

ids = None
grid = []
for w in (30, 45, 57, 72, 88):
    line = []
    for l in (0, 25, 50, 80, 110):
        raw_files = sorted(D.glob(f"sens_SENS_w{w}_l{l}_*.jsonl"))
        if raw_files:
            items = {v["id"]: v for p in raw_files for v in rows(p)}
            f1_vals = [evaluate_prediction(r["prediction"], r["gold_answers"])["f1"] for r in items.values()]
        else:
            items = indexed(f"sens_SENS_w{w}_l{l}_*.jsonl", f"sens_w{w}_l{l}")
            f1_vals = [r["f1"] for r in items.values()]
        assert len(items) == 120
        if ids is None:
            ids = set(items)
        assert ids == items.keys()
        line.append(float(np.mean(f1_vals)))
    grid.append(line)

print(collections.Counter(i.split("_")[0] for i in ids), np.min(grid), np.max(grid))
info["grid"] = grid
(V / "diagnostics.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

fig, ax = plt.subplots(figsize=(4.5, 2.65), layout="constrained")
ax.imshow(grid, cmap="GnBu", aspect="auto")
for i, row in enumerate(grid):
    for j, z in enumerate(row):
        ax.text(
            j,
            i,
            f"{z:.2f}",
            ha="center",
            va="center",
            color="white" if z > np.min(grid) + np.ptp(grid) * 0.65 else "#102a42",
        )
ax.set_xticks(range(5), ["0", "0.25", "0.50", "0.80", "1.10"])
ax.set_yticks(range(5), ["0.30", "0.45", "0.58", "0.72", "0.88"])
ax.set_xlabel("Redundancy penalty")
ax.set_ylabel("Cross-encoder weight")
fig.savefig(V / "grid.pdf")
plt.close(fig)
