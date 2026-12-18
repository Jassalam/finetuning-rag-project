"""Development: the Experiment 4 SmolLM2-1.7B adapters with MIN_SCORE=0.30 on holdout_v4. Never reads holdout_v5.

The threshold was fixed before this run from data/calibration/threshold_questions.json
only: 0.30 keeps 20 of 22 casually worded answerable calibration questions
(lowest 0.291, 0.297) and lets 2 of 20 off-topic ones through (0.304, 0.382).
Lowering the threshold also admits weaker 2nd/3rd chunks into the context, so
every case is re-answered. An answer whose text is identical to the
Experiment 4 answer for the same case keeps its blind label from there; only
new texts are labelled (blind: model fixed, seed hidden, shuffled).

  uv run python scripts/v4_1p7b_threshold.py run     # answer v4 + off-topic calibration, write blind file
  (label the items with "label": null in artifacts/experiments/v4_1p7b_t030/labels/to_label.json)
  uv run python scripts/v4_1p7b_threshold.py score
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cli import _build_index  # noqa: E402
from src.config import PINNED_REVISIONS, Settings  # noqa: E402
from src.cost import RunAnswer, blind_items, blind_key_map, read_labels, run_costs, write_labelling_files  # noqa: E402
from src.data import load_evaluation  # noqa: E402
from src.generation import HFGenerator, answer_question  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
SEEDS = (42, 7, 123)
MIN_SCORE = 0.30
CASES_FILE = ROOT / "data" / "evaluation" / "holdout_v4.json"
CALIBRATION = ROOT / "data" / "calibration" / "threshold_questions.json"
EXP4 = ROOT / "artifacts" / "experiments" / "v4_1p7b"
OUT = ROOT / "artifacts" / "experiments" / "v4_1p7b_t030"
BLIND_SEED = 30


def _exp4_labels() -> dict[tuple[str, str], str]:
    """(case_id, answer text) -> label from Experiment 4's blind labelling."""
    labels = read_labels(EXP4 / "labels")
    answers = json.loads((EXP4 / "answers.json").read_text())
    return {(a["case_id"], a["text"]): labels[(a["run"], a["case_id"])]
            for a in answers if (a["run"], a["case_id"]) in labels}


def run() -> None:
    base = replace(Settings.from_env(), min_score=MIN_SCORE)
    cases = load_evaluation(CASES_FILE)
    offtopic = json.loads(CALIBRATION.read_text())["unsupported"]
    index = _build_index(base)
    retrievals = {c.id: index.search(c.question, base.top_k, MIN_SCORE) for c in cases}
    answers, offtopic_rows = [], []
    for seed in SEEDS:
        run_name = f"1.7b-t030-seed{seed}"
        s = replace(base, base_model=MODEL, base_model_revision=PINNED_REVISIONS[MODEL], random_seed=seed,
                    adapter_path=EXP4 / "adapters" / f"1.7b-seed{seed}")
        gen = HFGenerator(s, use_adapter=True)
        gen.generate([{"role": "user", "content": "warm-up"}])
        for c in cases:
            a = answer_question(c.question, "rag-lora", gen, retrieval=retrievals[c.id])
            answers.append({"run": run_name, "case_id": c.id, "outcome": a.outcome, "reason": a.reason,
                            "text": a.raw_text, "latency": a.latency_seconds})
        for q in offtopic:
            a = answer_question(q, "rag-lora", gen, index=index, settings=s)
            offtopic_rows.append({"run": run_name, "question": q, "top_score": a.top_score,
                                  "outcome": a.outcome, "text": a.raw_text})
        print(f"done {run_name}", flush=True)
        del gen
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "answers.json").write_text(json.dumps(answers, indent=2))
    (OUT / "offtopic.json").write_text(json.dumps(offtopic_rows, indent=2))
    ra = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    by_id = {c.id: c for c in cases}
    items = blind_items(ra, by_id, seed=BLIND_SEED)
    key_map = blind_key_map(ra, seed=BLIND_SEED)
    known = _exp4_labels()
    for item in items:
        run_name, case_id = key_map[item["key"]]
        text = next(a["text"] for a in answers if a["run"] == run_name and a["case_id"] == case_id)
        item["label"] = known.get((case_id, text))
        item["reused_from_experiment_4"] = item["label"] is not None
    write_labelling_files(items, key_map, OUT / "labels")
    new = sum(i["label"] is None for i in items)
    print(f"{len(items)} served answers; {len(items) - new} reuse Experiment 4 labels; {new} to label")


def score() -> None:
    cases = {c.id: c for c in load_evaluation(CASES_FILE)}
    answers = json.loads((OUT / "answers.json").read_text())
    labels = read_labels(OUT / "labels")
    ra = [RunAnswer(a["run"], a["case_id"], a["outcome"], a["text"]) for a in answers]
    costs = run_costs(ra, cases, labels)
    results = {}
    for run, c in costs.items():
        rows = [a for a in answers if a["run"] == run]
        lab = [labels.get((run, a["case_id"])) for a in rows if a["outcome"] == "answered"]
        sup = [a for a in rows if not cases[a["case_id"]].should_abstain]
        uns = [a for a in rows if cases[a["case_id"]].should_abstain]
        results[run] = {**c, **{k: lab.count(k) for k in ("correct", "incomplete", "wrong", "invented", "restates")},
                        "answerable_served": sum(a["outcome"] == "answered" for a in sup),
                        "unanswerable_served": sum(a["outcome"] == "answered" for a in uns),
                        "threshold_blocked": sum("below threshold" in a["reason"] for a in rows),
                        "rejected": sum(a["outcome"] == "rejected" for a in rows)}
        r = results[run]
        print(f"{run:<18} cost={r['mean_cost']:.3f} unsafe={r['unsafe']} correct={r['correct']} "
              f"incomplete={r['incomplete']} wrong={r['wrong']} invented={r['invented']} restates={r['restates']} "
              f"ans_served={r['answerable_served']}/15 uns_served={r['unanswerable_served']}/15 "
              f"blocked={r['threshold_blocked']} rejected={r['rejected']}")
    m = [results[f"1.7b-t030-seed{s}"]["mean_cost"] for s in SEEDS]
    print(f"1.7B @0.30: seed-mean cost {statistics.fmean(m):.3f} ({' / '.join(f'{x:.3f}' for x in m)})")
    off = json.loads((OUT / "offtopic.json").read_text())
    for s in SEEDS:
        rows = [o for o in off if o["run"] == f"1.7b-t030-seed{s}"]
        print(f"off-topic seed {s}: passed threshold {sum(o['top_score'] >= MIN_SCORE for o in rows)}/20, "
              f"served {sum(o['outcome'] == 'answered' for o in rows)}/20")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
