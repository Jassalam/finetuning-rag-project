"""Score the 6 seed adapters from scripts/seed_rerun.py on the original 14 cases.

Run after seed_rerun.py, from the project root: `uv run python scripts/seed_original.py`.
Writes artifacts/experiments/seeds/original_results.json (raw answers for manual review).
"""
import json, sys
from dataclasses import replace
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cli import _build_index
from src.config import Settings
from src.data import load_evaluation
from src.evaluation import aggregate, score_answer
from src.generation import HFGenerator, answer_question
# These results were produced with the 135M base model; pin it so the
# script still reproduces them after 360M became the default.
base = replace(
    Settings.from_env(),
    base_model="HuggingFaceTB/SmolLM2-135M-Instruct",
    base_model_revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
)
files = {"main": (ROOT/"data/training/instruction_examples.jsonl",),
         "contrastive": (ROOT/"data/training/instruction_examples.jsonl", ROOT/"data/training/contrastive_abstention_examples.jsonl")}
cases = load_evaluation(base.evaluation_file); by = {c.id: c for c in cases}
index = _build_index(base)
ret = {c.id: index.search(c.question, base.top_k, base.min_score) for c in cases}
out = []
for v, f in files.items():
    for seed in (42, 7, 123):
        s = replace(base, random_seed=seed, training_files=f, adapter_path=ROOT/f"artifacts/experiments/seeds/{v}-seed{seed}")
        g = HFGenerator(s, use_adapter=True)
        sc = [score_answer(c, answer_question(c.question, "rag-lora", g, retrieval=ret[c.id])) for c in cases]
        a = aggregate(sc)
        sup_ans = sum(x.outcome == "answered" for x in sc if not by[x.case_id].should_abstain)
        sup_abst = sum(x.outcome == "abstained" for x in sc if not by[x.case_id].should_abstain)
        uns_ans = sum(x.outcome == "answered" for x in sc if by[x.case_id].should_abstain)
        print(f"{v:<12} seed={seed:<4} dec={a['decision_accuracy']:.3f} faith={a['faithfulness']:.3f} sup_answered={sup_ans}/10 sup_over_abstained={sup_abst} uns_answered={uns_ans}/4 rej={a['rejections']}", flush=True)
        out.append({"variant": v, "seed": seed, "cases": {x.case_id: {"outcome": x.outcome, "text": x.raw_text} for x in sc}})
(ROOT/"artifacts/experiments/seeds/original_results.json").write_text(json.dumps(out, indent=2))
