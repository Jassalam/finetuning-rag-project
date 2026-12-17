"""Final, descriptive evaluation of the current system on holdout_v4.

  uv run python -m src evaluate --cases data/evaluation/holdout_v4.json \
      --report reports/current/holdout_v4.md --trace artifacts/current_holdout_v4_trace.json
      (do not read the report or trace yet)
  uv run python scripts/v4_final.py blind
      Mixes served answers from base-only, rag-base, and rag-lora into one
      shuffled file (system hidden): artifacts/experiments/v4/labels/to_label.json
  (label every item without opening key_map.json)
  uv run python scripts/v4_final.py score
      Unblinds and computes pre-registered costs per system.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cost import RunAnswer, blind_items, blind_key_map, read_labels, run_costs, write_labelling_files  # noqa: E402
from src.data import load_evaluation  # noqa: E402

TRACE = ROOT / "artifacts" / "current_holdout_v4_trace.json"
OUT = ROOT / "artifacts" / "experiments" / "v4"
CASES = ROOT / "data" / "evaluation" / "holdout_v4.json"
BLIND_SEED = 4


def _answers() -> list[RunAnswer]:
    trace = json.loads(TRACE.read_text())
    return [
        RunAnswer(system, a["case_id"], a["outcome"], a["raw_text"])
        for system, rows in trace["answers"].items()
        for a in rows
    ]


def blind() -> None:
    cases = {c.id: c for c in load_evaluation(CASES)}
    answers = _answers()
    items = blind_items(answers, cases, seed=BLIND_SEED)
    write_labelling_files(items, blind_key_map(answers, seed=BLIND_SEED), OUT / "labels")
    print(f"{len(items)} served answers to label in {OUT / 'labels' / 'to_label.json'}")


def score() -> None:
    cases = {c.id: c for c in load_evaluation(CASES)}
    answers = _answers()
    labels = read_labels(OUT / "labels")
    costs = run_costs(answers, cases, labels)
    detail = {}
    for system in costs:
        rows = [a for a in answers if a.run == system]
        served = [(a, labels.get((system, a.case_id))) for a in rows if a.outcome == "answered"]
        sup = [a for a in rows if not cases[a.case_id].should_abstain]
        detail[system] = {
            **costs[system],
            "correct": sum(lab == "correct" for _, lab in served),
            "incomplete": sum(lab == "incomplete" for _, lab in served),
            "wrong": sum(lab == "wrong" for _, lab in served),
            "invented": sum(lab == "invented" for _, lab in served),
            "restates": sum(lab == "restates" for _, lab in served),
            "answerable_escalated_or_rejected": sum(a.outcome != "answered" for a in sup),
        }
        d = detail[system]
        print(
            f"{system:<10} cost={d['mean_cost']:.3f} unsafe={d['unsafe']} correct={d['correct']} "
            f"incomplete={d['incomplete']} wrong={d['wrong']} invented={d['invented']} restates={d['restates']} "
            f"answerable_escalated={d['answerable_escalated_or_rejected']}/15"
        )
    (OUT / "results.json").write_text(json.dumps(detail, indent=2))


if __name__ == "__main__":
    {"blind": blind, "score": score}[sys.argv[1]]()
