"""Regression checks for the text-free release and optional live workflow."""
import json
from pathlib import Path

import pytest
from brace_rag.discourse_graph import decompose_passages_to_units
from experiments.step4_run_main_and_ablations import require_b7_contexts

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("value", [None, "", "  "])
def test_b7_rejects_missing_compression(value):
    with pytest.raises(ValueError, match="--with-b7"):
        require_b7_contexts({"sample": [{"record": {"llmlingua2_context": value}}]})
    require_b7_contexts({"sample": [{"record": {"llmlingua2_context": "compressed"}}]})


def test_archived_prefixes():
    p = [{"title": "Example", "sentences": ["Example is a place.", "The district grew.",
                                            "The race ended.", "It was late."]}]
    archived = decompose_passages_to_units(p, archived_features=True)
    assert [x.has_anaphora_repair for x in archived] == [False, False, False, True]
    assert all(x.has_anaphora_repair for x in decompose_passages_to_units(p)[1:])


def test_published_replay_is_score_based():
    stats = json.loads((ROOT / "verification/stats.json").read_text())
    assert stats["replay_match_basis"] == "F1 and context tokens only"
