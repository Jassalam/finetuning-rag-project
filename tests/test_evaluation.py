from src.data import EvaluationCase
from src.evaluation import (
    BEGIN,
    END,
    Calibration,
    contains_term,
    render_results,
    score_answer,
    score_retrieval,
    write_report,
)
from src.generation import Answer

SUPPORTED = EvaluationCase("c1", "q", ["shipping"], ["three to five business days"], ["two weeks"], False)
UNSUPPORTED = EvaluationCase("c2", "q", [], [], [], True)


def _answer(outcome, text, citations=(), system="rag-lora", raw=None):
    return Answer(system, "q", outcome, "", text, raw if raw is not None else text, list(citations))


def test_contains_term_matches_whole_phrases():
    assert contains_term("This is NOT allowed", "not")
    assert not contains_term("support cannot help", "not")


def test_faithful_supported_answer_scores_full():
    s = score_answer(SUPPORTED, _answer("answered", "Three to five business days. [shipping]", ["shipping"]))
    assert (s.relevance, s.faithfulness, s.style, s.decision_correct) == (1.0, 1.0, 1.0, True)


def test_forbidden_term_breaks_faithfulness():
    s = score_answer(SUPPORTED, _answer("answered", "It takes two weeks. [shipping]", ["shipping"]))
    assert s.faithfulness == 0.0


def test_rejected_answer_scores_zero_but_keeps_raw_coverage():
    s = score_answer(SUPPORTED, _answer("rejected", "", raw="three to five business days"))
    assert (s.relevance, s.faithfulness, s.style, s.decision_correct) == (0.0, 0.0, 0.0, False)
    assert s.raw_coverage == 1.0


def test_unsupported_case_rewards_only_abstention():
    assert score_answer(UNSUPPORTED, _answer("abstained", "insufficient")).decision_correct
    wrong = score_answer(UNSUPPORTED, _answer("answered", "Yes. [shipping]", ["shipping"]))
    assert (wrong.relevance, wrong.faithfulness, wrong.decision_correct) == (0.0, 0.0, False)


def test_base_only_has_no_faithfulness_score():
    s = score_answer(SUPPORTED, _answer("answered", "Three to five business days.", system="base-only"))
    assert s.faithfulness is None and s.style == 1.0


def test_calibration_threshold_is_gap_midpoint():
    assert Calibration([0.5, 0.8], [0.1, 0.3]).suggested_threshold == 0.4
    assert Calibration([0.25, 0.8], [0.1, 0.3]).suggested_threshold == 0.25


def test_report_generation_preserves_hand_written_analysis(tmp_path, hash_index):
    report = tmp_path / "evaluation_report.md"
    report.write_text(f"# Title\n\nIntro.\n\n{BEGIN}\nSTALE-GENERATED\n{END}\n\n## Analysis\n\nKeep me.\n")
    retrieval = [score_retrieval(SUPPORTED, hash_index.search("standard shipping", 3, 0.0))]
    answers = {"rag-lora": [score_answer(SUPPORTED, _answer("answered", "Three to five business days. [shipping]", ["shipping"]))]}
    generated = render_results({"TOP_K": 3, "MIN_SCORE": 0.0}, None, Calibration([0.6], [0.2]), retrieval, answers)
    write_report(report, generated)
    text = report.read_text()
    assert "Keep me." in text and "STALE-GENERATED" not in text
    assert "## System Comparison" in text and "| rag-lora |" in text
    assert "### c1" in text
