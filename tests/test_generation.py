import pytest

from src.generation import answer_question, validate_citations
from src.prompts import SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("raw", "outcome"),
    [
        ("Takes three to five business days. [shipping]", "answered"),
        ("Takes three to five business days.", "rejected"),
        ("Refund it. [refunds]", "rejected"),  # refunds was not retrieved
        ("Takes 3-5 days [shipping] and refunds apply [refunds].", "rejected"),  # one invented
        ("The approved material is insufficient. Escalate for manual review.", "abstained"),
    ],
)
def test_validate_citations(raw, outcome):
    assert validate_citations(raw, ["shipping", "response-style"])[0] == outcome


def test_rejected_text_is_never_served(hash_index, fake_generator):
    gen = fake_generator("Support can change it anytime.")
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    answer = answer_question("q", "rag-base", gen, retrieval=result)
    assert answer.outcome == "rejected"
    assert answer.text == ""
    assert answer.raw_text == "Support can change it anytime."


def test_both_rag_systems_get_identical_prompts(hash_index, fake_generator):
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    base, lora = fake_generator(), fake_generator()
    answer_question("How long is shipping?", "rag-base", base, retrieval=result)
    answer_question("How long is shipping?", "rag-lora", lora, retrieval=result)
    assert base.calls == lora.calls
    system, user = base.calls[0]
    assert system["content"] == SYSTEM_PROMPT
    assert "[shipping]" in user["content"] and "Question: How long is shipping?" in user["content"]


def test_valid_answer_records_citations(hash_index, fake_generator):
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    answer = answer_question("q", "rag-lora", fake_generator(), retrieval=result)
    assert answer.outcome == "answered"
    assert answer.citations == ["shipping"]


def test_base_only_skips_retrieval(fake_generator):
    gen = fake_generator("Probably a week.")
    answer = answer_question("How long is shipping?", "base-only", gen)
    assert answer.outcome == "answered"
    assert "Context" not in gen.calls[0][-1]["content"]
