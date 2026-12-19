"""Check benchmark hashes and consistency of archived metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "01_Recombined_Datasets"
PRED_DIR = PROJECT_ROOT / "03_Experimental_Outputs" / "raw_predictions"
TABLE_DIR = PROJECT_ROOT / "03_Experimental_Outputs" / "summary_tables"


def test_disjoint_dev_test_ids_and_sha256():
    manifest = json.loads((DATA_DIR / "dataset_split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["master_seed"] == 20261202
    assert manifest["total_dev_queries"] == 400
    assert manifest["total_test_queries"] == 1600
    assert manifest["stress_subset_queries"] == 200
    assert manifest["dev_test_id_overlap"] == 0

    missing = [fname for fname in manifest["sha256_checksums"] if not (DATA_DIR / fname).exists()]
    if missing:
        pytest.skip(
            "Local benchmark split JSONLs excluded from public release; run step1_prepare_datasets.py to reconstruct."
        )

    for fname, exp_sha in manifest["sha256_checksums"].items():
        actual_sha = hashlib.sha256((DATA_DIR / fname).read_bytes()).hexdigest()
        assert actual_sha == exp_sha, f"SHA-256 mismatch on {fname}"

    dev_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "dev_400_calibration.jsonl", encoding="utf-8")
        if line.strip()
    }
    test_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "test_1600_benchmark.jsonl", encoding="utf-8")
        if line.strip()
    }
    stress_ids = {
        json.loads(line)["id"]
        for line in open(DATA_DIR / "noise_stress_subset.jsonl", encoding="utf-8")
        if line.strip()
    }
    assert len(dev_ids) == 400
    assert len(test_ids) == 1600
    assert len(stress_ids) == 200
    assert len(dev_ids & test_ids) == 0
    assert len(dev_ids & stress_ids) == 0
    assert stress_ids <= test_ids


def test_table1_matches_raw_jsonl_logs():
    t1_path = TABLE_DIR / "table1_main_comparison.json"
    if not t1_path.exists():
        pytest.skip("Table 1 not generated yet")
    if not any(PRED_DIR.glob("main_*.jsonl")):
        pytest.skip("Raw prediction JSONLs excluded from public release")

    t1 = json.loads(t1_path.read_text(encoding="utf-8"))
    assert len(t1) == 11, f"Expected 11 methods (B1-B10 + BRACE-RAG), got {len(t1)}"
    for method_name, m_obj in t1.items():
        for ds_name, ds_metrics in m_obj["datasets"].items():
            jsonl_file = PRED_DIR / f"main_{method_name}_{ds_name}.jsonl"
            assert jsonl_file.exists(), f"Missing raw prediction log: {jsonl_file}"
            rows = [json.loads(l) for l in open(jsonl_file, encoding="utf-8") if l.strip()]
            assert len(rows) == 400, f"Expected 400 rows in {jsonl_file.name}, got {len(rows)}"

            recomp_em = float(np.mean([r["em"] for r in rows]))
            recomp_f1 = float(np.mean([r["f1"] for r in rows]))
            recomp_tok = float(np.mean([r["context_tokens"] for r in rows]))
            recomp_lat = float(np.mean([r["end_to_end_ms"] for r in rows]))

            assert abs(recomp_em - ds_metrics["em"]) < 1e-4
            assert abs(recomp_f1 - ds_metrics["f1"]) < 1e-4
            assert abs(recomp_tok - ds_metrics["avg_context_tokens"]) < 1e-4
            assert abs(recomp_lat - ds_metrics["avg_latency_ms"]) < 1e-3


def test_table2_ablations_match_raw_jsonl_logs():
    t2_path = TABLE_DIR / "table2_ablation_study.json"
    if not t2_path.exists():
        pytest.skip("Table 2 not generated yet")
    if not any(PRED_DIR.glob("ablation_*.jsonl")):
        pytest.skip("Ablation prediction JSONLs excluded from public release")

    t2 = json.loads(t2_path.read_text(encoding="utf-8"))
    for ab_name, ab_obj in t2.items():
        for ds_name, ds_metrics in ab_obj["datasets"].items():
            jsonl_file = PRED_DIR / f"ablation_{ab_name}_{ds_name}.jsonl"
            assert jsonl_file.exists(), f"Missing ablation log: {jsonl_file}"
            rows = [json.loads(l) for l in open(jsonl_file, encoding="utf-8") if l.strip()]
            assert len(rows) == 400
            assert abs(float(np.mean([r["f1"] for r in rows])) - ds_metrics["f1"]) < 1e-4


def test_historical_hardware_profiling_additive_conservation():
    t5_path = TABLE_DIR / "table5_apple_m6_hardware_profiling.json"
    if not t5_path.exists():
        pytest.skip("Table 5 not generated yet")

    t5 = json.loads(t5_path.read_text(encoding="utf-8"))
    for slm_name, h in t5.items():
        comp_sum = round(h["total_refinement_overhead_ms"] + h["slm_generation_brace_ms"], 2)
        assert abs(comp_sum - round(h["end_to_end_brace_ms"], 2)) < 0.05, (
            f"Additive latency mismatch for {slm_name}: {comp_sum} vs {h['end_to_end_brace_ms']}"
        )


def test_stress_pool_lengths_and_support():
    from collections import Counter

    stress_path = DATA_DIR / "noise_stress_subset.jsonl"
    if not stress_path.exists():
        pytest.skip("Local stress split JSONL excluded from public release")

    records = [json.loads(s) for s in stress_path.read_text(encoding="utf-8").splitlines()]
    assert Counter(len(t["passages"]) for t in records) == {19: 2, 20: 198}
    assert all(1 <= sum(p["is_supporting"] for p in t["passages"]) <= 6 for t in records)


def test_restricted_pool_and_common_header_cost():
    from dataclasses import dataclass
    from brace_rag.submodular_selector import restricted_problem

    @dataclass
    class Unit:
        doc_idx: int
        header_token_count: int
        body_token_count: int = 10
        token_count: int = 0

    units = [Unit(1, 100), Unit(1, 4), Unit(1, 7), Unit(2, 3)]
    scores = np.array([1, 3, 2, 4])
    pool, values, emb = restricted_problem(units, scores, np.eye(4), limit=3)
    assert values.tolist() == [4, 3, 2]
    assert emb.argmax(1).tolist() == [3, 1, 2]
    assert [u.token_count for u in pool] == [13, 17, 17]
    assert units[1].header_token_count == 4


def test_replay_and_archive_match_by_question_id():
    v_dir = PROJECT_ROOT / "verification"
    if not any(v_dir.glob("main_*.jsonl")) or not any(PRED_DIR.glob("main_*.jsonl")):
        pytest.skip("Per-question prediction JSONLs excluded from public release")

    for method in ("B2_FullTopK", "BRACE_RAG"):
        paths = sorted(v_dir.glob(f"main_{method}_*.jsonl"))
        assert len(paths) == 4
        for path in paths:
            def predictions(f):
                rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
                assert len(rows) == len({row["id"] for row in rows}) == 400
                return {row["id"]: row["prediction"] for row in rows}
            assert predictions(path) == predictions(PRED_DIR / path.name)


def test_text_free_per_question_metrics_match_verified_stats():
    import csv

    v_dir = PROJECT_ROOT / "verification"
    csv_path = v_dir / "per_question_metrics.csv"
    stats_path = v_dir / "stats.json"
    assert csv_path.exists() and stats_path.exists()

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    by_series = {}
    with csv_path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["series", "dataset", "id", "em", "f1", "context_tokens"]
        for row in reader:
            by_series.setdefault(row["series"], []).append(
                (float(row["em"]), float(row["f1"]), int(row["context_tokens"]))
            )

    series_names = [f"main_B{i}" for i in range(1, 11)] + ["main_BRACE_RAG"]
    for idx, s_name in enumerate(series_names):
        vals = by_series[s_name]
        assert len(vals) == 1600
        means = [float(np.mean([v[k] for v in vals])) for k in (0, 1, 2)]
        assert np.allclose(means, stats["main"][idx], atol=1e-10)

