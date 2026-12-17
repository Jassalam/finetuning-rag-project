"""Development runs for the over-escalation fix. Never reads holdout_v5.

Development data only: holdout_v4 (already spent on the final evaluation) and
the calibration questions in data/calibration/. A fix that wins here is judged once,
later, on holdout_v5 under a pre-registered rule.

  uv run python scripts/overescalation_dev.py probe ADAPTER_DIR MIN_SCORE [TRAINING_FILES]
      Answers v4 and the off-topic calibration questions with rag-lora at the
      given threshold and prints each outcome. If TRAINING_FILES is given, it
      first trains ADAPTER_DIR on those files (seed from RANDOM_SEED, default 42).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cli import _build_index  # noqa: E402
from src.config import Settings  # noqa: E402
from src.data import load_evaluation  # noqa: E402
from src.generation import HFGenerator, answer_question  # noqa: E402

DEV_CASES = ROOT / "data" / "evaluation" / "holdout_v4.json"
CALIBRATION = ROOT / "data" / "calibration" / "threshold_questions.json"


def probe(adapter_dir: str, min_score: str, training_files: str | None = None) -> None:
    s = replace(Settings.from_env(), adapter_path=ROOT / adapter_dir, min_score=float(min_score))
    if training_files:
        from src.training import train_adapter

        s = replace(s, training_files=tuple(ROOT / p for p in training_files.split(",")))
        train_adapter(s, log=lambda *_: None)
    assert "holdout_v5" not in str(DEV_CASES)
    index = _build_index(s)
    gen = HFGenerator(s, use_adapter=True)
    cal = json.loads(CALIBRATION.read_text())
    offtopic = cal["unsupported"] + cal.get("unsupported_extra", [])
    rows = [(c.id, c.question, c.should_abstain) for c in load_evaluation(DEV_CASES)]
    rows += [(f"offtopic-{i}", q, True) for i, q in enumerate(offtopic)]
    tally = Counter()
    for cid, q, abstain in rows:
        a = answer_question(q, "rag-lora", gen, index=index, settings=s)
        kind = "uns" if abstain else "sup"
        group = "offtopic" if cid.startswith("offtopic") else kind
        tally[(group, a.outcome)] += 1
        print(f"{cid:<34} {a.top_score if a.top_score is not None else '':<7} {a.outcome:<9} {' '.join(a.raw_text.split())[:110]}")
    for k, v in sorted(tally.items()):
        print(k, v)


if __name__ == "__main__":
    {"probe": probe}[sys.argv[1]](*sys.argv[2:])
