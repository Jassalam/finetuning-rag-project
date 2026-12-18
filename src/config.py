"""Runtime settings loaded from `.env`, with pinned model revisions."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 360M became the main base model after the pre-registered comparison on
# holdout_v3 (reports/experiments/v3_360m_comparison.md). Known models keep
# pinned revisions so earlier results stay reproducible.
PINNED_REVISIONS = {
    "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": "31b70e2e869a7173562077fd711b654946d38674",
}
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEFAULT_BASE_REVISION = PINNED_REVISIONS[DEFAULT_BASE_MODEL]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Supplied examples first, then the adopted contrastive abstention pairs
# (Experiment 2, adopted after a 3-seed rerun on holdout_v2).
DEFAULT_TRAINING_FILES = (
    "data/training/instruction_examples.jsonl,data/training/contrastive_abstention_examples.jsonl"
)

# LoRA hyperparameters are fixed in code so the report can state them exactly.
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ("q_proj", "v_proj")


@dataclass(frozen=True)
class Settings:
    knowledge_base_dir: Path
    training_files: tuple[Path, ...]  # supplied examples first, then supplementary files
    evaluation_file: Path
    holdout_file: Path  # second held-out set, written after the first benchmark
    calibration_file: Path
    adapter_path: Path
    reports_dir: Path
    storage_path: Path | None
    base_model: str
    base_model_revision: str | None
    embedding_model: str
    embedding_revision: str | None
    top_k: int
    min_score: float
    max_sequence_length: int
    max_new_tokens: int
    train_epochs: int
    learning_rate: float
    random_seed: int
    # Optional separate floor for context chunks after the top one (None = MIN_SCORE).
    context_min_score: float | None = None

    @classmethod
    def from_env(cls, root: Path = PROJECT_ROOT) -> "Settings":
        load_dotenv(root / ".env")
        base_model = os.getenv("BASE_MODEL") or DEFAULT_BASE_MODEL
        embedding_model = os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
        storage = os.getenv("VECTOR_STORAGE_PATH", "")
        settings = cls(
            knowledge_base_dir=root / "data" / "knowledge_base",
            training_files=tuple(
                root / p.strip() for p in (os.getenv("TRAINING_FILES") or DEFAULT_TRAINING_FILES).split(",") if p.strip()
            )
            + tuple(
                root / p.strip() for p in os.getenv("EXTRA_TRAINING_FILES", "").split(",") if p.strip()
            ),
            evaluation_file=root / "data" / "evaluation" / "cases.json",
            holdout_file=root / "data" / "evaluation" / "holdout_v2.json",
            calibration_file=root / "data" / "calibration" / "threshold_questions.json",
            adapter_path=root / (os.getenv("ADAPTER_PATH") or "artifacts/support-lora-adapter"),
            reports_dir=root / "reports",
            storage_path=root / storage if storage else None,
            base_model=base_model,
            base_model_revision=os.getenv("BASE_MODEL_REVISION")
            or PINNED_REVISIONS.get(base_model),
            embedding_model=embedding_model,
            embedding_revision=os.getenv("EMBEDDING_REVISION")
            or (DEFAULT_EMBEDDING_REVISION if embedding_model == DEFAULT_EMBEDDING_MODEL else None),
            top_k=int(os.getenv("TOP_K", "3")),
            min_score=float(os.getenv("MIN_SCORE", "0.44")),
            max_sequence_length=int(os.getenv("MAX_SEQUENCE_LENGTH", "256")),
            max_new_tokens=int(os.getenv("MAX_NEW_TOKENS", "80")),
            train_epochs=int(os.getenv("TRAIN_EPOCHS", "8")),
            learning_rate=float(os.getenv("LEARNING_RATE", "0.0002")),
            random_seed=int(os.getenv("RANDOM_SEED", "42")),
            context_min_score=float(os.environ["CONTEXT_MIN_SCORE"]) if os.getenv("CONTEXT_MIN_SCORE") else None,
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for name in ("top_k", "max_sequence_length", "max_new_tokens", "train_epochs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name.upper()} must be positive")
        if not -1.0 <= self.min_score <= 1.0:
            raise ValueError("MIN_SCORE must be a cosine similarity in [-1, 1]")
        if self.context_min_score is not None and not -1.0 <= self.context_min_score <= 1.0:
            raise ValueError("CONTEXT_MIN_SCORE must be a cosine similarity in [-1, 1]")
        for path in self.training_files:
            if not path.exists():
                raise ValueError(f"training file not found: {path}")
        if self.learning_rate <= 0:
            raise ValueError("LEARNING_RATE must be positive")
