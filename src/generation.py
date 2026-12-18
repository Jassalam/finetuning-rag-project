"""Answer paths (base-only, baseline RAG, hybrid RAG + LoRA) and citation validation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

import torch

from .config import Settings
from .data import CITATION_PATTERN
from .prompts import ABSTAIN_MARKER, build_messages, format_context
from .retrieval import PolicyIndex, RetrievalResult
from .training import SequenceTooLongError, load_training_summary, pick_device, render_prompt

SystemName = Literal["base-only", "rag-base", "rag-lora"]
Outcome = Literal["answered", "abstained", "rejected"]
SYSTEMS: tuple[SystemName, ...] = ("base-only", "rag-base", "rag-lora")


class Generator(Protocol):
    name: str

    def generate(self, messages: list[dict[str, str]]) -> str: ...


class HFGenerator:
    """Greedy decoding with SmolLM2, optionally with the trained LoRA adapter loaded."""

    def __init__(self, settings: Settings, use_adapter: bool):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.settings = settings
        self.device = pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(settings.base_model, revision=settings.base_model_revision)
        model = AutoModelForCausalLM.from_pretrained(
            settings.base_model, revision=settings.base_model_revision, dtype=torch.float32
        )
        if use_adapter:
            from peft import PeftModel

            load_training_summary(settings)  # refuses stale/mismatched adapters
            model = PeftModel.from_pretrained(model, str(settings.adapter_path))
        self.model = model.to(self.device).eval()
        self.name = f"{settings.base_model} + {'LoRA adapter' if use_adapter else 'no adapter'}"

    @torch.no_grad()
    def generate(self, messages: list[dict[str, str]]) -> str:
        prompt = render_prompt(self.tokenizer, messages)
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        if ids.shape[1] > self.settings.max_sequence_length:
            raise SequenceTooLongError(
                f"prompt needs {ids.shape[1]} tokens > MAX_SEQUENCE_LENGTH={self.settings.max_sequence_length}"
            )
        ids = ids.to(self.device)
        output = self.model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=self.settings.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return self.tokenizer.decode(output[0, ids.shape[1] :], skip_special_tokens=True).strip()


@dataclass
class Answer:
    system: SystemName
    question: str
    outcome: Outcome
    reason: str
    text: str  # the served reply; empty unless outcome == "answered" or a model abstention
    raw_text: str  # whatever the model generated, kept for inspection even if rejected
    citations: list[str] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    top_score: float | None = None
    latency_seconds: float = 0.0


def validate_citations(raw: str, allowed_sources: list[str]) -> tuple[Outcome, str, list[str]]:
    """Accept a reply only if it cites >=1 retrieved source and invents none."""
    if ABSTAIN_MARKER in raw.lower():
        return "abstained", "model abstained", []
    cited = list(dict.fromkeys(CITATION_PATTERN.findall(raw)))
    if not cited:
        return "rejected", "no citation", []
    invented = [c for c in cited if c not in allowed_sources]
    if invented:
        return "rejected", f"cites unretrieved source(s): {', '.join(invented)}", cited
    return "answered", "citations valid", cited


def answer_question(
    question: str,
    system: SystemName,
    generator: Generator,
    index: PolicyIndex | None = None,
    retrieval: RetrievalResult | None = None,
    settings: Settings | None = None,
) -> Answer:
    """Run one answer path. Pass a precomputed `retrieval` to share it across systems."""
    started = time.perf_counter()

    if system == "base-only":
        raw = generator.generate(build_messages(None, question))
        abstained = ABSTAIN_MARKER in raw.lower()
        return Answer(
            system,
            question,
            "abstained" if abstained else "answered",
            "model abstained" if abstained else "no evidence (citations not checked)",
            raw,
            raw,
            latency_seconds=time.perf_counter() - started,
        )

    if retrieval is None:
        if index is None or settings is None:
            raise ValueError("RAG systems need an index and settings, or a precomputed retrieval")
        retrieval = index.search(question, settings.top_k, settings.min_score, settings.context_min_score)

    if not retrieval.supported:
        return Answer(
            system,
            question,
            "abstained",
            f"top score {retrieval.top_score:.3f} below threshold {retrieval.min_score:.2f}",
            "The approved material is insufficient. Escalate for manual review.",
            "",
            top_score=retrieval.top_score,
            latency_seconds=time.perf_counter() - started,
        )

    raw = generator.generate(build_messages(format_context(retrieval.evidence), question))
    outcome, reason, cited = validate_citations(raw, retrieval.source_ids)
    return Answer(
        system,
        question,
        outcome,
        reason,
        raw if outcome != "rejected" else "",
        raw,
        citations=cited,
        retrieved_sources=retrieval.source_ids,
        top_score=retrieval.top_score,
        latency_seconds=time.perf_counter() - started,
    )
