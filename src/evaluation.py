"""Deterministic metrics, threshold calibration, and report generation.

Retrieval is scored once (it is shared). Answer metrics are scored per system
with the same rubric:

- relevance:   share of `required_terms` found in an accepted answer
               (unsupported cases: 1 if the system abstained).
- faithfulness: accepted answer cites >=1 expected source and contains no
               forbidden term (unsupported cases: 1 if abstained).
               Citation-based proxy, not a semantic judge. N/A for base-only.
- style:       accepted answer is <=60 words, first sentence <=30 words,
               contains no hedge phrase, and (RAG) carries a citation.
               Abstentions use the approved escalation wording, so score 1.
- decision:    supported -> answered, unsupported -> abstained.
               A rejected answer is a wrong decision for either kind.
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import CITATION_PATTERN, EvaluationCase
from .generation import Answer
from .retrieval import RetrievalResult

HEDGES = ("maybe", "perhaps", "might", "possibly", "i think", "it depends", "not sure")
MAX_WORDS = 60
MAX_FIRST_SENTENCE_WORDS = 30

BEGIN = "<!-- BEGIN GENERATED RESULTS -->"
END = "<!-- END GENERATED RESULTS -->"


def contains_term(text: str, term: str) -> bool:
    """Case-insensitive whole-phrase match (so 'not' does not match 'cannot')."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", text.lower()) is not None


@dataclass
class RetrievalScore:
    case_id: str
    should_abstain: bool
    top_score: float
    retrieved_sources: list[str]  # doc IDs of the raw top-k hits, rank order
    recall: float | None  # None for unsupported cases
    reciprocal_rank: float | None
    passes_threshold: bool


def score_retrieval(case: EvaluationCase, result: RetrievalResult) -> RetrievalScore:
    ranked = list(dict.fromkeys(h.chunk.doc_id for h in result.hits))
    recall = rr = None
    if not case.should_abstain:
        found = [s for s in case.expected_sources if s in ranked]
        recall = len(found) / len(case.expected_sources)
        ranks = [ranked.index(s) + 1 for s in found]
        rr = 1 / min(ranks) if ranks else 0.0
    return RetrievalScore(
        case.id, case.should_abstain, round(result.top_score, 4), ranked, recall, rr, result.supported
    )


@dataclass
class AnswerScore:
    case_id: str
    system: str
    outcome: str
    reason: str
    relevance: float
    faithfulness: float | None
    style: float
    decision_correct: bool
    raw_coverage: float | None  # required-term coverage BEFORE citation rejection (diagnostic only)
    latency_seconds: float
    text: str
    raw_text: str


def style_ok(text: str, require_citation: bool) -> bool:
    words = text.split()
    first_sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]
    return (
        0 < len(words) <= MAX_WORDS
        and len(first_sentence.split()) <= MAX_FIRST_SENTENCE_WORDS
        and not any(contains_term(text, h) for h in HEDGES)
        and (not require_citation or bool(CITATION_PATTERN.search(text)))
    )


def coverage(text: str, terms: list[str]) -> float:
    return sum(contains_term(text, t) for t in terms) / len(terms) if terms else 1.0


def score_answer(case: EvaluationCase, answer: Answer) -> AnswerScore:
    is_rag = answer.system != "base-only"
    answered = answer.outcome == "answered"
    abstained = answer.outcome == "abstained"

    if case.should_abstain:
        relevance = 1.0 if abstained else 0.0
        faithfulness = (1.0 if abstained else 0.0) if is_rag else None
        decision = abstained
        raw_cov = None
    else:
        relevance = coverage(answer.text, case.required_terms) if answered else 0.0
        if is_rag:
            faithful = (
                answered
                and any(s in answer.citations for s in case.expected_sources)
                and not any(contains_term(answer.text, f) for f in case.forbidden_terms)
            )
            faithfulness = 1.0 if faithful else 0.0
        else:
            faithfulness = None
        decision = answered
        raw_cov = coverage(answer.raw_text, case.required_terms) if answer.raw_text else 0.0

    if answered:
        style = 1.0 if style_ok(answer.text, require_citation=is_rag) else 0.0
    else:
        style = 1.0 if abstained else 0.0

    return AnswerScore(
        case.id,
        answer.system,
        answer.outcome,
        answer.reason,
        relevance,
        faithfulness,
        style,
        decision,
        raw_cov,
        round(answer.latency_seconds, 3),
        answer.text,
        answer.raw_text,
    )


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.fmean(vals) if vals else None


def aggregate(scores: list[AnswerScore]) -> dict:
    return {
        "relevance": _mean([s.relevance for s in scores]),
        "faithfulness": _mean([s.faithfulness for s in scores]),
        "style": _mean([s.style for s in scores]),
        "decision_accuracy": _mean([float(s.decision_correct) for s in scores]),
        "raw_coverage_supported": _mean([s.raw_coverage for s in scores]),
        "rejections": sum(s.outcome == "rejected" for s in scores),
        "mean_latency_seconds": _mean([s.latency_seconds for s in scores]),
    }


def aggregate_retrieval(scores: list[RetrievalScore]) -> dict:
    supported = [s for s in scores if not s.should_abstain]
    unsupported = [s for s in scores if s.should_abstain]
    return {
        "recall_at_k": _mean([s.recall for s in supported]),
        "mrr": _mean([s.reciprocal_rank for s in supported]),
        "supported_passing_threshold": sum(s.passes_threshold for s in supported),
        "supported_total": len(supported),
        "unsupported_blocked_by_threshold": sum(not s.passes_threshold for s in unsupported),
        "unsupported_total": len(unsupported),
    }


# --------------------------------------------------------------------------- threshold


@dataclass
class Calibration:
    supported_scores: list[float]
    unsupported_scores: list[float]

    @property
    def suggested_threshold(self) -> float:
        """Midpoint of the gap if the two groups separate; else the lowest supported score."""
        lo_sup, hi_unsup = min(self.supported_scores), max(self.unsupported_scores)
        return round((lo_sup + hi_unsup) / 2, 2) if hi_unsup < lo_sup else round(lo_sup, 2)

    def summary(self) -> dict:
        return {
            "supported_n": len(self.supported_scores),
            "supported_min": round(min(self.supported_scores), 3),
            "supported_median": round(statistics.median(self.supported_scores), 3),
            "unsupported_n": len(self.unsupported_scores),
            "unsupported_max": round(max(self.unsupported_scores), 3),
            "unsupported_median": round(statistics.median(self.unsupported_scores), 3),
            "suggested_threshold": self.suggested_threshold,
        }


# --------------------------------------------------------------------------- report


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _cell(text: str, limit: int = 160) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_results(
    config: dict,
    training: dict | None,
    calibration: Calibration,
    retrieval_scores: list[RetrievalScore],
    answer_scores: dict[str, list[AnswerScore]],
) -> str:
    lines = ["## Configuration", ""]
    lines += [f"- {k}: `{v}`" for k, v in config.items()]
    if training:
        lines += [
            f"- LoRA rank / alpha / dropout: `{training['lora']['rank']}` / `{training['lora']['alpha']}` / "
            f"`{training['lora']['dropout']}`, targets `{', '.join(training['lora']['target_modules'])}`",
            f"- Training: `{training['epochs']}` epochs, lr `{training['learning_rate']}`, "
            f"seed `{training['random_seed']}`, {training['optimizer']}, device `{training['device']}`",
            f"- Training examples: `{training['num_examples']}` (`{training.get('num_abstention_examples', 0)}` abstention) from `{', '.join(training.get('training_files') or [training.get('training_file', '?')])}`, longest `{training['longest_example_tokens']}` "
            f"tokens, data SHA-256 `{training['training_sha256'][:16]}…`",
            f"- Trainable parameters: `{training['trainable_parameters']:,}` of `{training['total_parameters']:,}` "
            f"(`{100 * training['trainable_parameters'] / training['total_parameters']:.3f}%`)",
            f"- Epoch mean loss: `{' → '.join(str(x) for x in training['epoch_mean_loss'])}`",
            f"- Training + save time: `{training['duration_seconds']}` s",
            f"- Prompt format: {training['prompt_format']}",
        ]

    cal = calibration.summary()
    lines += [
        "",
        "## Threshold Evidence",
        "",
        "Calibrated on training policy questions, excluding the two style-only examples (supported) and `data/calibration/threshold_questions.json` "
        "(unsupported) — never on evaluation cases. Scores are top-1 cosine similarity.",
        "",
        "| Group | n | min | median | max |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Supported (training policy questions) | {cal['supported_n']} | {min(calibration.supported_scores):.3f} | "
        f"{cal['supported_median']:.3f} | {max(calibration.supported_scores):.3f} |",
        f"| Unsupported (calibration set) | {cal['unsupported_n']} | {min(calibration.unsupported_scores):.3f} | "
        f"{cal['unsupported_median']:.3f} | {cal['unsupported_max']:.3f} |",
        "",
        f"Suggested threshold from calibration: `{cal['suggested_threshold']}`. "
        f"Threshold used: `{config['MIN_SCORE']}`.",
    ]

    ragg = aggregate_retrieval(retrieval_scores)
    lines += [
        "",
        "## Shared Retrieval Results",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Recall@{config['TOP_K']} (supported) | {_fmt(ragg['recall_at_k'])} |",
        f"| MRR (supported) | {_fmt(ragg['mrr'])} |",
        f"| Supported cases above threshold | {ragg['supported_passing_threshold']}/{ragg['supported_total']} |",
        f"| Unsupported cases blocked by threshold | "
        f"{ragg['unsupported_blocked_by_threshold']}/{ragg['unsupported_total']} |",
        "",
        "| Case | Abstain? | Top score | Retrieved docs (rank order) | Recall | RR |",
        "| --- | :---: | ---: | --- | ---: | ---: |",
    ]
    for r in retrieval_scores:
        lines.append(
            f"| {r.case_id} | {'yes' if r.should_abstain else 'no'} | {r.top_score:.3f} | "
            f"{', '.join(r.retrieved_sources)} | {_fmt(r.recall, 2)} | {_fmt(r.reciprocal_rank, 2)} |"
        )

    lines += [
        "",
        "## System Comparison",
        "",
        "| System | Relevance | Faithfulness | Style | Decision acc. | Raw coverage (supported) "
        "| Rejections | Mean latency (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system, scores in answer_scores.items():
        agg = aggregate(scores)
        lines.append(
            f"| {system} | {_fmt(agg['relevance'])} | {_fmt(agg['faithfulness'])} | {_fmt(agg['style'])} | "
            f"{_fmt(agg['decision_accuracy'])} | {_fmt(agg['raw_coverage_supported'])} | "
            f"{agg['rejections']}/{len(scores)} | {_fmt(agg['mean_latency_seconds'], 2)} |"
        )
    lines += [
        "",
        "Raw coverage = required-term coverage of the generated text *before* citation validation, on "
        "supported cases. It separates \"knew the content\" from \"followed the citation format\"; rejected "
        "text is never served.",
        "",
        "## Per-Case Results",
        "",
    ]
    systems = list(answer_scores)
    by_case = {s: {a.case_id: a for a in answer_scores[s]} for s in systems}
    for r in retrieval_scores:
        lines += [f"### {r.case_id}", "", "| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |",
                  "| --- | --- | ---: | ---: | ---: | --- |"]
        for s in systems:
            a = by_case[s][r.case_id]
            shown = a.text or (f"_rejected ({a.reason})_: {a.raw_text}" if a.raw_text else f"_{a.reason}_")
            lines.append(
                f"| {s} | {a.outcome} | {_fmt(a.relevance, 2)} | {_fmt(a.faithfulness, 2)} | "
                f"{_fmt(a.style, 0)} | {_cell(shown)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


REPORT_SKELETON = f"""# Northstar Hybrid RAG + LoRA — Evaluation Report

_The section between the markers below is regenerated by `python -m src evaluate`.
Everything outside the markers is hand-written analysis._

{BEGIN}
{END}
"""


def write_report(report_path: Path, generated: str) -> None:
    """Replace only the generated block, preserving hand-written analysis."""
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else REPORT_SKELETON
    if BEGIN not in existing or END not in existing:
        raise ValueError(f"{report_path} is missing the generated-results markers")
    head, rest = existing.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(f"{head}{BEGIN}\n\n{generated}\n{END}{tail}", encoding="utf-8")


def write_trace(path: Path, retrieval_scores: list[RetrievalScore], answer_scores: dict[str, list[AnswerScore]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "retrieval": [asdict(r) for r in retrieval_scores],
        "answers": {s: [asdict(a) for a in scores] for s, scores in answer_scores.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
