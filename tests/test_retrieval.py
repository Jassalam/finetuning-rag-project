from src.generation import answer_question
from src.retrieval import chunk_documents


def test_chunks_keep_source_metadata(policies):
    chunks = chunk_documents(policies)
    assert {c.doc_id for c in chunks} == {p.doc_id for p in policies}
    for c in chunks:
        assert c.title and c.text and c.position >= 0
        assert "\n" not in c.text  # line wraps joined
    shipping = [c for c in chunks if c.doc_id == "shipping"]
    assert [c.position for c in shipping] == list(range(len(shipping)))
    assert shipping[0].title == "Shipping Policy"


def test_vector_store_returns_metadata(hash_index):
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    assert len(result.hits) == 3
    top = result.hits[0].chunk
    assert top.doc_id == "shipping" and top.title == "Shipping Policy" and top.position == 0
    assert "three to five business days" in top.text
    assert result.hits[0].score >= result.hits[1].score


def test_evidence_and_sources_respect_threshold(hash_index):
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.3)
    assert all(h.score >= 0.3 for h in result.evidence)
    assert result.source_ids[0] == "shipping"


def test_unsupported_question_abstains_without_calling_model(hash_index, settings, fake_generator):
    gen = fake_generator()
    result = hash_index.search("zebra quantum lasagna", top_k=3, min_score=0.5)
    assert not result.supported
    answer = answer_question("zebra quantum lasagna", "rag-lora", gen, retrieval=result)
    assert answer.outcome == "abstained"
    assert "insufficient" in answer.text
    assert gen.calls == []


def test_context_threshold_defaults_to_answer_gate(hash_index):
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    assert result.evidence == [h for h in result.hits if h.score >= 0.0]


def test_context_threshold_filters_only_chunks_after_the_top_one(hash_index):
    probe = hash_index.search("standard shipping business days", top_k=3, min_score=0.0)
    top = probe.hits[0].score
    # Gate below every hit; context floor above every hit: only the top chunk is used.
    result = hash_index.search("standard shipping business days", top_k=3, min_score=0.0, context_min_score=top + 0.01)
    assert result.supported
    assert result.evidence == result.hits[:1]
    # A gate the top hit misses still means no evidence, whatever the context floor.
    blocked = hash_index.search("standard shipping business days", top_k=3, min_score=top + 0.01, context_min_score=0.0)
    assert not blocked.supported and blocked.evidence == []
