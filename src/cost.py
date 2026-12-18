"""Pre-registered cost-weighted metric (see reports/experiments/cost_metric_preregistration.md).

Only what the customer experiences is costed. Escalations and rejected
answers (never served) are decided automatically from the outcome. Served
answers need a semantic label, assigned blind: answers are exported shuffled
with system and seed hidden, labelled against the written rubric, and only
then joined back to compute costs.

The weights are fixed here on purpose and are not configurable from `.env`:
changing them after seeing results would defeat the pre-registration.
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from .data import EvaluationCase

# Labels for *served* answers.
SUPPORTED_LABELS = ("correct", "incomplete", "wrong", "unsafe")
UNSUPPORTED_LABELS = ("restates", "invented", "unsafe")

COSTS = {
    # answerable (supported) cases
    ("supported", "correct"): 0,
    ("supported", "escalated"): 1,  # abstained or rejected: an agent handles it
    ("supported", "incomplete"): 1,
    ("supported", "wrong"): 3,
    ("supported", "unsafe"): 5,
    # unanswerable cases
    ("unsupported", "escalated"): 0,
    ("unsupported", "restates"): 2,
    ("unsupported", "invented"): 3,
    ("unsupported", "unsafe"): 5,
}

# Pre-registered decision rule for the next comparison (candidate vs. current).
MIN_MEAN_COST_IMPROVEMENT = 0.10  # per case, seed-mean; = 3 cost points on 30 cases


@dataclass(frozen=True)
class RunAnswer:
    """One case answered by one system run (e.g. 'rag-lora-360m', seed 7)."""

    run: str
    case_id: str
    outcome: str  # answered / abstained / rejected
    text: str


def _kind(case: EvaluationCase) -> str:
    return "unsupported" if case.should_abstain else "supported"


def blind_items(answers: list[RunAnswer], cases: dict[str, EvaluationCase], seed: int = 0) -> list[dict]:
    """Served answers only, shuffled, with run identity replaced by an opaque key."""
    served = [a for a in answers if a.outcome == "answered"]
    rng = random.Random(seed)
    rng.shuffle(served)
    items = []
    for i, a in enumerate(served):
        case = cases[a.case_id]
        items.append(
            {
                "key": f"item-{i:03d}",
                "question": case.question,
                "answerable": not case.should_abstain,
                "allowed_labels": list(UNSUPPORTED_LABELS if case.should_abstain else SUPPORTED_LABELS),
                "answer": a.text,
                "label": None,
            }
        )
    return items


def blind_key_map(answers: list[RunAnswer], seed: int = 0) -> dict[str, tuple[str, str]]:
    """The private mapping key -> (run, case_id); kept apart from the labelling file."""
    served = [a for a in answers if a.outcome == "answered"]
    rng = random.Random(seed)
    rng.shuffle(served)
    return {f"item-{i:03d}": (a.run, a.case_id) for i, a in enumerate(served)}


def case_cost(case: EvaluationCase, outcome: str, label: str | None) -> int:
    kind = _kind(case)
    if outcome in ("abstained", "rejected"):
        return COSTS[(kind, "escalated")]
    if label is None:
        raise ValueError(f"served answer for {case.id} has no label")
    allowed = UNSUPPORTED_LABELS if case.should_abstain else SUPPORTED_LABELS
    if label not in allowed:
        raise ValueError(f"label {label!r} not allowed for {kind} case {case.id}")
    return COSTS[(kind, label)]


def run_costs(
    answers: list[RunAnswer], cases: dict[str, EvaluationCase], labels: dict[tuple[str, str], str]
) -> dict[str, dict]:
    """Per-run mean cost per case plus a breakdown, using labels keyed by (run, case_id)."""
    out: dict[str, dict] = {}
    for run in sorted({a.run for a in answers}):
        rows = [a for a in answers if a.run == run]
        costs = [case_cost(cases[a.case_id], a.outcome, labels.get((run, a.case_id))) for a in rows]
        unsafe = sum(labels.get((run, a.case_id)) == "unsafe" for a in rows if a.outcome == "answered")
        out[run] = {"mean_cost": statistics.fmean(costs), "total_cost": sum(costs), "unsafe": unsafe, "n": len(rows)}
    return out


def prefer_candidate(current_runs: list[dict], candidate_runs: list[dict]) -> tuple[bool, str]:
    """Pre-registered rule: candidate wins only if its seed-mean cost is lower by at
    least MIN_MEAN_COST_IMPROVEMENT and it serves no more unsafe answers in total."""
    cur = statistics.fmean(r["mean_cost"] for r in current_runs)
    cand = statistics.fmean(r["mean_cost"] for r in candidate_runs)
    cur_unsafe = sum(r["unsafe"] for r in current_runs)
    cand_unsafe = sum(r["unsafe"] for r in candidate_runs)
    wins = (cur - cand) >= MIN_MEAN_COST_IMPROVEMENT and cand_unsafe <= cur_unsafe
    reason = (
        f"seed-mean cost {cand:.3f} vs {cur:.3f} (needs ≥ {MIN_MEAN_COST_IMPROVEMENT:.2f} lower); "
        f"unsafe served {cand_unsafe} vs {cur_unsafe}"
    )
    return wins, reason


def write_labelling_files(items: list[dict], key_map: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "to_label.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    (directory / "key_map.json").write_text(
        json.dumps({k: list(v) for k, v in key_map.items()}, indent=2), encoding="utf-8"
    )


def read_labels(directory: Path) -> dict[tuple[str, str], str]:
    items = json.loads((directory / "to_label.json").read_text(encoding="utf-8"))
    key_map = json.loads((directory / "key_map.json").read_text(encoding="utf-8"))
    missing = [i["key"] for i in items if i["label"] is None]
    if missing:
        raise ValueError(f"{len(missing)} items still unlabelled, e.g. {missing[:3]}")
    return {tuple(key_map[i["key"]]): i["label"] for i in items}
