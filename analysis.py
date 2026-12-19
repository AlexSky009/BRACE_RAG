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
ds = ["hotpotqa", "2wikimultihopqa", "musique", "triviaqa"]
names = ["HotpotQA", "2WikiMultiHopQA", "MuSiQue", "TriviaQA"]


def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


_CSV_CACHE = None


def _get_csv_cache():
    global _CSV_CACHE
    if _CSV_CACHE is None:
        _CSV_CACHE = {}
        with CSV_PATH.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                _CSV_CACHE.setdefault(r["series"], {})[r["id"]] = {
                    "id": r["id"],
                    "dataset": r["dataset"],
                    "em": float(r["em"]),
                    "f1": float(r["f1"]),
                    "context_tokens": int(r["context_tokens"]),
                }
    return _CSV_CACHE


def get(pat, n=1600, d=D, series=None):
    files = sorted(d.glob(pat + ".jsonl"))
    if files:
        a = {}
        count = 0
        for f in files:
            for r in read(f):
                count += 1
                a[r["id"]] = r
                score = evaluate_prediction(r["prediction"], r["gold_answers"])
                assert all(abs(score[k] - r[k]) < 1e-4 for k in ("em", "f1")), f
        assert count == len(a) == n, (pat, count, len(a))
        return a
    assert series is not None and CSV_PATH.exists(), f"Missing {pat} and fallback {series}"
    a = _get_csv_cache()[series]
    assert len(a) == n, (series, len(a), n)
    return a


def avg(a, k="f1"):
    return float(np.mean([r[k] for r in a.values()]))


def vals(a, b):
    assert a.keys() == b.keys()
    return np.array([a[i]["f1"] - b[i]["f1"] for i in sorted(a)])


def boot(x):
    rng = np.random.default_rng(20261202)
    y = np.hstack([rng.choice(x, (500, len(x))).mean(1) for _ in range(20)])
    return [
        float(x.mean()),
        *[float(v) for v in np.percentile(y, [2.5, 97.5])],
        float((1 + sum(abs(y - x.mean()) >= abs(x.mean()))) / 10001),
    ]


def summary(a):
    return [avg(a, k) for k in ("em", "f1", "context_tokens")]


base = [get(f"main_B{i}_*", 1600, D, series=f"main_B{i}") for i in range(1, 11)]
c = get("main_BRACE_RAG_*", 1600, D, series="main_BRACE_RAG")
out = {"main": [summary(a) for a in base + [c]], "diff": [boot(vals(c, b)) for b in base]}


def holm(p):
    o = np.argsort(p)
    v = np.zeros(len(p))
    v[o] = np.minimum(1, np.maximum.accumulate(np.array(p)[o] * np.arange(len(p), 0, -1)))
    return v.tolist()


out["padj"] = holm([v[3] for v in out["diff"]])
abl = [get(f"ablation_A{i}_*", 1600, D, series=f"ablation_A{i}") for i in range(1, 8)]
out["ablation"] = [summary(a) + boot(vals(c, a)) for a in abl]
out["holm"] = holm([v[-1] for v in out["ablation"]])

if (V / "provenance.jsonl").exists():
    prov = {r["id"]: r for r in read(V / "provenance.jsonl")}
else:
    supp_main = {}
    with SUPP_SCORES.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["method"] == "main":
                supp_main[(r["dataset"], int(r["position"]))] = int(float(r["cap"]))
    by_ds = {t: [] for t in ds}
    with CSV_PATH.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["series"] == "main_BRACE_RAG":
                by_ds[r["dataset"]].append(r["id"])
    prov = {
        qid: {"id": qid, "budget": supp_main[(t, pos)]}
        for t, qids in by_ds.items()
        for pos, qid in enumerate(qids, 1)
    }

assert prov.keys() == c.keys()
out["budget"] = []
for a, mode in [(c, 1), (abl[4], 0)]:
    x = np.array([v["context_tokens"] - (prov[i]["budget"] if mode else 340) for i, v in a.items()])
    out["budget"].append([int(sum(x > 0)), *[float(v) for v in np.percentile(x, [50, 95, 100])]])

out["cross"] = {}
for mod in ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Llama-3.2-3B"]:
    a = [
        get(f"cross_slm_{mod}-Instruct-4bit_{k}_*", 800, D, series=f"cross_{mod}_{k}")
        for k in ["Full_TopK", "Cross_Chunk_Top4", "Window_Pruner", "BRACE_RAG"]
    ]
    out["cross"][mod] = [avg(q) for q in a] + boot(vals(a[-1], a[0]))

plt.rcParams.update(
    {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
)
teal = "#006f73"
red = "#a94720"
gray = "#53647a"
fig, ax = plt.subplots(2, 2, figsize=(7.1, 4.6), layout="constrained")
out["budget_curve"] = {}
for j, (t, name, g) in enumerate(zip(ds, names, ax.flat)):
    aa = [get(f"pareto_BRACE_B{k}_{t}", 100, D, series=f"pareto_B{k}_{t}") for k in (130, 220, 340, 480, 680)]
    ids = aa[0].keys()
    assert all(a.keys() == ids for a in aa)
    comp = [{i: a[i] for i in ids} for a in [base[8], base[9]]]
    ps = np.array([[avg(a, "context_tokens"), avg(a)] for a in aa + comp])
    out["budget_curve"][t] = ps.tolist()
    g.plot(*ps[:5].T, "o-", color=teal, label="BRACE-RAG", ms=4)
    g.plot(*ps[5], "^", color=red, label="B9")
    g.plot(*ps[6], "s", color=gray, label="B10")
    g.set_title(f"({chr(97 + j)})   " + name, loc="left", weight="bold")
    g.grid(axis="y", color="#dde3e6")
    g.set_axisbelow(True)
    if j % 2 == 0:
        g.set_ylabel("F1 (%)")
    if j > 1:
        g.set_xlabel("Mean context length (tokens)")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
fig.savefig(V / "budget.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.1, 2.5), layout="constrained")
for i, v in enumerate(out["ablation"]):
    d, l, h = v[3:6]
    ax.plot([l, h], [i, i], lw=1.8, color=teal if out["holm"][i] < 0.05 else gray)
    ax.scatter(d, i, marker="D" if out["holm"][i] < 0.05 else "o", color=teal if out["holm"][i] < 0.05 else gray, s=23)
ax.axvline(0, color="0.45", ls="--", lw=0.9)
ax.set_yticks(
    range(7),
    ["A1  Bridge", "A2  Calibration", "A3  Lexical", "A4  Selection", "A5  Budget", "A6  Ordering", "A7  Anchoring"],
)
ax.invert_yaxis()
ax.set_xlabel("F1 difference (percentage points), full method minus variant")
fig.savefig(V / "ablation.pdf")
plt.close(fig)

has_raw_replay = all(len(list(V.glob(p))) == 4 for p in ("main_BRACE*.jsonl", "main_B2*.jsonl"))
if has_raw_replay or CSV_PATH.exists():
    a = get("main_BRACE*", 1600, V, series="replay_BRACE_RAG")
    b = get("main_B2*", 1600, V, series="replay_B2")
    strings = has_raw_replay and all("prediction" in row for group in (c, base[1], a, b) for row in group.values())
    out["replay_match_basis"] = "answer strings" if strings else "F1 and context tokens only"
    if strings:
        match_c = sum(a[i]["prediction"] == c[i]["prediction"] for i in a)
        match_b = sum(b[i]["prediction"] == base[1][i]["prediction"] for i in b)
    else:
        match_c = sum(
            abs(a[i]["f1"] - c[i]["f1"]) < 1e-9 and a[i]["context_tokens"] == c[i]["context_tokens"] for i in a
        )
        match_b = sum(
            abs(b[i]["f1"] - base[1][i]["f1"]) < 1e-9 and b[i]["context_tokens"] == base[1][i]["context_tokens"]
            for i in b
        )
    out["replay"] = [summary(a), summary(b), boot(vals(a, b)), int(match_c), int(match_b)]
    out["datasets"] = []
    for t in ds:
        p, q = [{k: v for k, v in h.items() if v["dataset"] == t} for h in (a, b)]
        out["datasets"].append(summary(p) + summary(q) + boot(vals(p, q)))

if (V / "profile.jsonl").exists() and len(read(V / "profile.jsonl")) == 80:
    p = read(V / "profile.jsonl")
    out["profile"] = {
        k: {
            z: np.percentile([v[z] for v in p if v["method"] == k], [50, 95, 100]).tolist()
            for z in ("prep", "total", "mlxGiB", "prompt", "completion", "f1")
        }
        for k in ["B2", "BRACE"]
    }
    out["profile_f1"] = [float(np.mean([v["f1"] for v in p if v["method"] == k])) for k in ["B2", "BRACE"]]
    paired = {r["id"]: {} for r in p}
    for r in p:
        paired[r["id"]][r["method"]] = r
    assert len(paired) == 40 and all(
        set(x) == {"B2", "BRACE"} and x["B2"]["ds"] == x["BRACE"]["ds"] for x in paired.values()
    )
    series = list(paired.values())
    out["faster"] = sum(x["BRACE"]["total"] < x["B2"]["total"] for x in series)
    out["over85"] = sum(x["BRACE"]["prep"] > 85 for x in series)
    out["median_ratio"] = float(np.median([x["B2"]["total"] / x["BRACE"]["total"] for x in series]))
    out["latency_differences"] = boot(np.array([x["B2"]["total"] - x["BRACE"]["total"] for x in series]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.95), layout="constrained")
    top = max(v["total"] for v in p) * 1.08
    ax.plot([0, top], [0, top], ls="--", color=gray, lw=0.9)
    for j, (dataset, name) in enumerate(zip(ds, names)):
        sub = [a for a in series if a["BRACE"]["ds"] == dataset]
        xx = [a["B2"]["total"] for a in sub]
        yy = [a["BRACE"]["total"] for a in sub]
        ax.scatter(
            xx,
            yy,
            marker=["o", "s", "D", "^"][j],
            color=[teal, gray, "#d2832b", "#874677"][j],
            label=name,
            s=22,
            alpha=0.9,
            edgecolors="white",
            linewidth=0.35,
        )
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Full context (ms)", ylabel="BRACE-RAG (ms)")
    ax.set_title("(a)   Request latency", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper left", handletextpad=0.18)
    for j, k in enumerate(["B2", "BRACE"]):
        obs = sorted([x[k]["total"] for x in series])
        bx.step(
            obs,
            np.arange(1, 41) / 40 * 100,
            where="post",
            ls=["--", "-"][j],
            lw=1.65,
            label=["Full context", "BRACE-RAG"][j],
            color=[gray, teal][j],
        )
    bx.set(xlabel="Time to final answer (ms)", ylabel="Completed requests (%)", ylim=(0, 105))
    bx.set_title("(b)   Empirical distribution", loc="left", weight="bold")
    bx.legend(frameon=False, loc="lower right", fontsize=8)
    fig.savefig(V / "timing.pdf")
    plt.close(fig)

if len(list(V.glob("stress_STRESS*jsonl"))) == 4 or CSV_PATH.exists():
    out["stress"] = []
    step_deltas = []
    for k in [6, 10, 15, 20]:
        a = get(f"stress_STRESS_K{k}_BRACE*", 200, V, series=f"stress_K{k}_BRACE")
        b = get(f"stress_STRESS_K{k}_Full*", 200, D, series=f"stress_K{k}_Full")
        out["stress"].append([avg(a), avg(b), *boot(vals(a, b))])
        step_deltas.append(vals(a, b))
        if k == 6:
            ids = set(a)
        assert ids == a.keys()
    out["stress_last_increment"] = boot(step_deltas[-1] - step_deltas[-2])

if len(list(V.glob("control_*jsonl"))) == 12 or CSV_PATH.exists():
    out["controls"] = {}
    a = get("main_BRACE*", 1600, V, series="replay_BRACE_RAG")
    for key in ["rank", "fixed", "order"]:
        q = get("control_" + key + "_*", 400, V, series=f"control_{key}")
        if key == "rank":
            control_ids = set(q)
        assert control_ids == q.keys()
        h = {i: a[i] for i in q}
        out["controls"][key] = (
            summary(q)
            + boot(vals(h, q))
            + [float(np.mean([abs(h[i]["context_tokens"] - q[i]["context_tokens"]) for i in q]))]
        )
    out["controls"]["reference"] = summary(h)
    out["control_holm"] = holm([out["controls"][k][6] for k in ["rank", "fixed", "order"]])

(V / "stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
for k, v in out.items():
    if k not in ["budget_curve", "diff"]:
        print(k, str(v)[:680])
