"""Development comparison: SmolLM2-1.7B vs. the current 360M on holdout_v4. Never reads holdout_v5.

holdout_v4 is spent (final evaluation), so this is development evidence only.
Both models use the current training data, MIN_SCORE, and seeds 42, 7, 123.
The 360M adapters are the ones trained for the v3 comparison (same data;
360m-seed42 is byte-identical to the main adapter).

  uv run python scripts/v4_1p7b_dev.py run     # train 1.7B x 3 seeds, answer v4 with all 6 runs, write blind file
  (label artifacts/experiments/v4_1p7b/labels/to_label.json without opening key_map.json)
  uv run python scripts/v4_1p7b_dev.py score   # unblind, cost per run and per model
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
from src.config import PINNED_REVISIONS, Settings  # noqa: E402
from src.cost import RunAnswer, blind_items, blind_key_map, read_labels, run_costs, write_labelling_files  # noqa: E402
from src.data import load_evaluation  # noqa: E402
from src.generation import HFGenerator, answer_question  # noqa: E402

MODELS = {"360m": "HuggingFaceTB/SmolLM2-360M-Instruct", "1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
SEEDS = (42, 7, 123)
CASES_FILE = ROOT / "data" / "evaluation" / "holdout_v4.json"
OUT = ROOT / "artifacts" / "experiments" / "v4_1p7b"
V3_ADAPTERS = ROOT / "artifacts" / "experiments" / "v3" / "adapters"
BLIND_SEED = 17


def run() -> None:
    from src.training import train_adapter

    base = Settings.from_env()
    cases = load_evaluation(CASES_FILE)
    index = _build_index(base)
    retrievals = {c.id: index.search(c.question, base.top_k, base.min_score) for c in cases}
    answers, meta = [], {}
    for label, model in MODELS.items():
        for seed in SEEDS:
            run_name = f"{label}-seed{seed}"
            adapter = V3_ADAPTERS / run_name if label == "360m" else OUT / "adapters" / run_name
            s = replace(base, base_model=model, base_model_revision=PINNED_REVISIONS[model],
                        random_seed=seed, adapter_path=adapter)
            train_seconds = None
            if label == "1.7b":
                train_seconds = train_adapter(s, log=lambda *_: None)["duration_seconds"]
            gen = HFGenerator(s, use_adapter=True)
            gen.generate([{"role": "user", "content": "warm-up"}])
            for c in cases:
                a = answer_question(c.question, "rag-lora", gen, retrieval=retrievals[c.id])
                answers.append({"run": run_name, "case_id": c.id, "outcome": a.outcome, "reason": a.reason,
                                "text": a.raw_text, "latency": a.latency_seconds})
            meta[run_name] = {"model": model, "seed": seed, "train_seconds": train_seconds,
                              "adapter_bytes": (adapter / "adapter_model.safetensors").stat().st_size}
            print(f"done {run_name}", flush=True)
            del gen
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "answers.json").write_text(json.dumps(answers, indent=2))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    ra = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    items = blind_items(ra, {c.id: c for c in cases}, seed=BLIND_SEED)
    write_labelling_files(items, blind_key_map(ra, seed=BLIND_SEED), OUT / "labels")
    print(f"{len(items)} served answers to label in {OUT / 'labels' / 'to_label.json'}")


def score() -> None:
    cases = {c.id: c for c in load_evaluation(CASES_FILE)}
    answers = json.loads((OUT / "answers.json").read_text())
    meta = json.loads((OUT / "meta.json").read_text())
    labels = read_labels(OUT / "labels")
    ra = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    costs = run_costs(ra, cases, labels)
    results = {}
    for run, c in costs.items():
        rows = [a for a in answers if a["run"] == run]
        lab = [labels.get((run, a["case_id"])) for a in rows if a["outcome"] == "answered"]
        sup = [a for a in rows if not cases[a["case_id"]].should_abstain]
        uns = [a for a in rows if cases[a["case_id"]].should_abstain]
        results[run] = {**c, **meta[run],
                        **{k: lab.count(k) for k in ("correct", "incomplete", "wrong", "invented", "restates")},
                        "answerable_served": sum(a["outcome"] == "answered" for a in sup),
                        "unanswerable_served": sum(a["outcome"] == "answered" for a in uns),
                        "rejected": sum(a["outcome"] == "rejected" for a in rows),
                        "mean_latency": statistics.fmean(a["latency"] for a in rows)}
        r = results[run]
        print(f"{run:<12} cost={r['mean_cost']:.3f} unsafe={r['unsafe']} correct={r['correct']} "
              f"incomplete={r['incomplete']} wrong={r['wrong']} invented={r['invented']} restates={r['restates']} "
              f"ans_served={r['answerable_served']}/15 uns_served={r['unanswerable_served']}/15 "
              f"rejected={r['rejected']} lat={r['mean_latency']:.2f}s train={r['train_seconds']}")
    for label in MODELS:
        m = [results[f"{label}-seed{s}"]["mean_cost"] for s in SEEDS]
        print(f"{label}: seed-mean cost {statistics.fmean(m):.3f} ({' / '.join(f'{x:.3f}' for x in m)})")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
