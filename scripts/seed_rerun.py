"""Train main + contrastive adapters for 3 seeds and score rag-lora on holdout_v2.

Run from the project root: `uv run python scripts/seed_rerun.py`.
Writes artifacts/experiments/seeds/results.json (raw answers for manual review).
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cli import _build_index  # noqa: E402
from src.config import Settings  # noqa: E402
from src.data import load_evaluation  # noqa: E402
from src.evaluation import aggregate, score_answer  # noqa: E402
from src.generation import HFGenerator, answer_question  # noqa: E402
from src.training import train_adapter  # noqa: E402

SEEDS = (42, 7, 123)
OUT = ROOT / "artifacts" / "experiments" / "seeds"
# These results were produced with the 135M base model; pin it so the
# script still reproduces them after 360M became the default.
base = replace(
    Settings.from_env(),
    base_model="HuggingFaceTB/SmolLM2-135M-Instruct",
    base_model_revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
)
variants = {
    # Labels as in the reports: "main" = the first, supplied-only adapter.
    "main": (ROOT / "data/training/instruction_examples.jsonl",),
    "contrastive": (
        ROOT / "data/training/instruction_examples.jsonl",
        ROOT / "data/training/contrastive_abstention_examples.jsonl",
    ),
}

cases = load_evaluation(base.holdout_file)
index = _build_index(base)
retrievals = {c.id: index.search(c.question, base.top_k, base.min_score) for c in cases}

results = []
for variant, files in variants.items():
    for seed in SEEDS:
        s = replace(base, random_seed=seed, training_files=files, adapter_path=OUT / f"{variant}-seed{seed}")
        summary = train_adapter(s, log=lambda *_: None)
        gen = HFGenerator(s, use_adapter=True)
        scores = [
            score_answer(c, answer_question(c.question, "rag-lora", gen, retrieval=retrievals[c.id])) for c in cases
        ]
        by_id = {c.id: c for c in cases}
        agg = aggregate(scores)
        row = {
            "variant": variant,
            "seed": seed,
            "final_loss": summary["epoch_mean_loss"][-1],
            "decision_accuracy": agg["decision_accuracy"],
            "faithfulness": agg["faithfulness"],
            "relevance": agg["relevance"],
            "rejections": agg["rejections"],
            "supported_answered": sum(s.outcome == "answered" for s in scores if not by_id[s.case_id].should_abstain),
            "unsupported_answered": sum(s.outcome == "answered" for s in scores if by_id[s.case_id].should_abstain),
            "model_abstentions": sum(s.outcome == "abstained" and s.reason == "model abstained" for s in scores),
            "cases": {s.case_id: {"outcome": s.outcome, "text": s.raw_text} for s in scores},
        }
        results.append(row)
        print(
            f"{variant:<12} seed={seed:<4} loss={row['final_loss']:.3f} dec={row['decision_accuracy']:.3f} "
            f"faith={row['faithfulness']:.3f} sup_ans={row['supported_answered']}/8 "
            f"uns_ans={row['unsupported_answered']} model_abst={row['model_abstentions']} rej={row['rejections']}",
            flush=True,
        )

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "results.json").write_text(json.dumps(results, indent=2))
