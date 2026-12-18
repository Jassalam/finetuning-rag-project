import pytest

from src.cost import (
    COSTS,
    RunAnswer,
    blind_items,
    blind_key_map,
    case_cost,
    prefer_candidate,
    read_labels,
    run_costs,
    write_labelling_files,
)
from src.data import EvaluationCase

SUP = EvaluationCase("s1", "How long is standard shipping?", ["shipping"], [], [], False)
UNS = EvaluationCase("u1", "Does express ship on Saturdays?", [], [], [], True)
CASES = {"s1": SUP, "u1": UNS}


def test_escalations_and_rejections_cost_the_same():
    assert case_cost(SUP, "abstained", None) == case_cost(SUP, "rejected", None) == 1
    assert case_cost(UNS, "abstained", None) == case_cost(UNS, "rejected", None) == 0


def test_weights_order_harm():
    assert COSTS[("supported", "correct")] < COSTS[("supported", "escalated")] < COSTS[("supported", "wrong")]
    assert COSTS[("supported", "wrong")] < COSTS[("supported", "unsafe")]
    assert COSTS[("unsupported", "restates")] < COSTS[("unsupported", "invented")] < COSTS[("unsupported", "unsafe")]


def test_served_answer_needs_valid_label():
    with pytest.raises(ValueError, match="no label"):
        case_cost(SUP, "answered", None)
    with pytest.raises(ValueError, match="not allowed"):
        case_cost(UNS, "answered", "correct")


def test_blind_export_hides_run_and_skips_unserved(tmp_path):
    answers = [
        RunAnswer("current-seed42", "s1", "answered", "3-5 days [shipping]"),
        RunAnswer("current-seed42", "u1", "abstained", ""),
        RunAnswer("candidate-seed42", "s1", "answered", "Two weeks [shipping]"),
        RunAnswer("candidate-seed42", "u1", "answered", "Yes, Saturdays. [shipping]"),
    ]
    items = blind_items(answers, CASES)
    assert len(items) == 3
    assert all("run" not in i and "seed" not in str(i) and "case_id" not in i for i in items)

    write_labelling_files(items, blind_key_map(answers), tmp_path)
    with pytest.raises(ValueError, match="unlabelled"):
        read_labels(tmp_path)

    import json

    labelled = json.loads((tmp_path / "to_label.json").read_text())
    by_answer = {"3-5 days [shipping]": "correct", "Two weeks [shipping]": "wrong", "Yes, Saturdays. [shipping]": "invented"}
    for item in labelled:
        item["label"] = by_answer[item["answer"]]
    (tmp_path / "to_label.json").write_text(json.dumps(labelled))

    costs = run_costs(answers, CASES, read_labels(tmp_path))
    assert costs["current-seed42"]["mean_cost"] == 0.0
    assert costs["candidate-seed42"]["total_cost"] == 3 + 3


def test_decision_rule_requires_margin_and_no_extra_unsafe():
    current = [{"mean_cost": 1.00, "unsafe": 0}] * 3
    assert prefer_candidate(current, [{"mean_cost": 0.85, "unsafe": 0}] * 3)[0]
    assert not prefer_candidate(current, [{"mean_cost": 0.95, "unsafe": 0}] * 3)[0]  # margin too small
    assert not prefer_candidate(current, [{"mean_cost": 0.50, "unsafe": 1}] + [{"mean_cost": 0.50, "unsafe": 0}] * 2)[0]
