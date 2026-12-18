"""Pre-registered comparison: SmolLM2-360M vs. the current 135M adapter on holdout_v3.

See reports/experiments/cost_metric_preregistration.md. Two phases keep the
labelling blind:

  uv run python scripts/v3_comparison.py run
      Trains both models x 3 seeds on the current training data, answers
      holdout_v3 with rag-lora, and writes the blind labelling file
      artifacts/experiments/v3/labels/to_label.json. Prints no quality metrics.

  (label every item in to_label.json without opening key_map.json)

  uv run python scripts/v3_comparison.py score
      Joins labels back to runs, computes costs, applies the decision rule,
      and prints secondary metrics. Writes artifacts/experiments/v3/results.json.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cli import _build_index  # noqa: E402
from src.config import Settings  # noqa: E402
from src.cost import (  # noqa: E402
    RunAnswer,
    blind_items,
    blind_key_map,
    prefer_candidate,
    read_labels,
    run_costs,
    write_labelling_files,
)
from src.data import load_evaluation  # noqa: E402
from src.generation import HFGenerator, answer_question  # noqa: E402
from src.training import train_adapter  # noqa: E402

MODELS = {
    "135m": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
}
SEEDS = (42, 7, 123)
OUT = ROOT / "artifacts" / "experiments" / "v3"
CASES_FILE = ROOT / "data" / "evaluation" / "holdout_v3.json"
BLIND_SEED = 20261217


def run() -> None:
    base = Settings.from_env()
    cases = load_evaluation(CASES_FILE)
    index = _build_index(base)
    retrievals = {c.id: index.search(c.question, base.top_k, base.min_score) for c in cases}

    answers: list[dict] = []
    meta: dict[str, dict] = {}
    for label, (model, revision) in MODELS.items():
        for seed in SEEDS:
            run_name = f"{label}-seed{seed}"
            s = replace(
                base,
                base_model=model,
                base_model_revision=revision,
                random_seed=seed,
                adapter_path=OUT / "adapters" / run_name,
            )
            summary = train_adapter(s, log=lambda *_: None)
            gen = HFGenerator(s, use_adapter=True)
            gen.generate([{"role": "user", "content": "warm-up"}])
            started = time.perf_counter()
            for c in cases:
                a = answer_question(c.question, "rag-lora", gen, retrieval=retrievals[c.id])
                answers.append(
                    {"run": run_name, "case_id": c.id, "outcome": a.outcome, "reason": a.reason,
                     "text": a.raw_text, "latency": a.latency_seconds}
                )
            size = (s.adapter_path / "adapter_model.safetensors").stat().st_size
            meta[run_name] = {
                "model": model,
                "revision": revision,
                "seed": seed,
                "train_seconds": summary["duration_seconds"],
                "final_loss": summary["epoch_mean_loss"][-1],
                "trainable_parameters": summary["trainable_parameters"],
                "total_parameters": summary["total_parameters"],
                "adapter_bytes": size,
                "answer_seconds_total": round(time.perf_counter() - started, 2),
            }
            print(f"done {run_name}", flush=True)
            del gen

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "answers.json").write_text(json.dumps(answers, indent=2))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    run_answers = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    by_id = {c.id: c for c in cases}
    items = blind_items(run_answers, by_id, seed=BLIND_SEED)
    write_labelling_files(items, blind_key_map(run_answers, seed=BLIND_SEED), OUT / "labels")
    print(f"{len(items)} served answers to label in {OUT / 'labels' / 'to_label.json'}")


def score() -> None:
    cases = {c.id: c for c in load_evaluation(CASES_FILE)}
    answers = json.loads((OUT / "answers.json").read_text())
    meta = json.loads((OUT / "meta.json").read_text())
    labels = read_labels(OUT / "labels")
    run_answers = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    costs = run_costs(run_answers, cases, labels)

    def secondary(run: str) -> dict:
        rows = [a for a in answers if a["run"] == run]
        sup = [a for a in rows if not cases[a["case_id"]].should_abstain]
        uns = [a for a in rows if cases[a["case_id"]].should_abstain]
        correct_decisions = sum(a["outcome"] == "answered" for a in sup) + sum(a["outcome"] == "abstained" for a in uns)
        return {
            "decision_accuracy": correct_decisions / len(rows),
            "answerable_escalated_or_rejected": sum(a["outcome"] != "answered" for a in sup),
            "unanswerable_served": sum(a["outcome"] == "answered" for a in uns),
            "invented": sum(labels.get((run, a["case_id"])) == "invented" for a in uns if a["outcome"] == "answered"),
            "wrong": sum(labels.get((run, a["case_id"])) == "wrong" for a in sup if a["outcome"] == "answered"),
            "correct": sum(labels.get((run, a["case_id"])) == "correct" for a in sup if a["outcome"] == "answered"),
            "mean_latency": statistics.fmean(a["latency"] for a in rows),
        }

    results = {run: {**costs[run], **secondary(run), **meta[run]} for run in costs}
    current = [results[f"135m-seed{s}"] for s in SEEDS]
    candidate = [results[f"360m-seed{s}"] for s in SEEDS]
    wins, reason = prefer_candidate(current, candidate)
    (OUT / "results.json").write_text(json.dumps({"runs": results, "candidate_preferred": wins, "reason": reason}, indent=2))
    for run, r in results.items():
        print(
            f"{run:<14} cost={r['mean_cost']:.3f} unsafe={r['unsafe']} correct={r['correct']} wrong={r['wrong']} "
            f"invented={r['invented']} esc_answerable={r['answerable_escalated_or_rejected']} "
            f"served_unanswerable={r['unanswerable_served']} dec={r['decision_accuracy']:.3f} "
            f"lat={r['mean_latency']:.2f}s train={r['train_seconds']}s adapter={r['adapter_bytes'] / 1e6:.1f}MB"
        )
    print(f"\n360M preferred: {wins} ({reason})")


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
