"""The one prompt format shared by training, baseline RAG, and hybrid RAG + LoRA."""

from __future__ import annotations

from .retrieval import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a Northstar support assistant. Answer only from the context. "
    "Start with the direct answer, then the next action. Keep it concise. "
    "Cite every policy claim with its source ID in square brackets, e.g. [refunds]. "
    "If the context does not answer the question, reply exactly: "
    "The approved material is insufficient. Escalate for manual review."
)

# Base-only has no evidence, so it gets a system prompt without citation rules.
BASE_ONLY_SYSTEM_PROMPT = (
    "You are a Northstar support assistant. Answer concisely. If you do not know "
    "the company policy, reply exactly: The approved material is insufficient. "
    "Escalate for manual review."
)

ABSTAIN_MARKER = "approved material is insufficient"


def format_context(evidence: list[RetrievedChunk]) -> str:
    """Same `[source-id] text` layout as the training examples' context field."""
    return "\n".join(f"[{h.chunk.doc_id}] {h.chunk.text}" for h in evidence)


def build_messages(context: str | None, question: str) -> list[dict[str, str]]:
    if context is None:
        return [
            {"role": "system", "content": BASE_ONLY_SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
