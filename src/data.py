"""Load and validate the three separate data layers: policies, training, evaluation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PolicyDocument:
    doc_id: str  # filename stem, e.g. "refunds" — the stable citation ID
    title: str
    text: str  # body without the H1 title line


@dataclass(frozen=True)
class TrainingExample:
    id: str
    reference_ids: list[str]
    context: str
    question: str
    answer: str


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    forbidden_terms: list[str]
    should_abstain: bool


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class DataValidationError(ValueError):
    pass


def load_policies(directory: Path) -> list[PolicyDocument]:
    docs = []
    for path in sorted(directory.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        if not lines or not lines[0].startswith("# "):
            raise DataValidationError(f"{path.name}: first line must be a '# Title' heading")
        docs.append(
            PolicyDocument(
                doc_id=path.stem,
                title=lines[0][2:].strip(),
                text="\n".join(lines[1:]).strip(),
            )
        )
    if not docs:
        raise DataValidationError(f"no Markdown policies found in {directory}")
    return docs


def load_training(path: Path) -> list[TrainingExample]:
    examples = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        missing = [k for k in ("id", "reference_ids", "context", "question", "answer") if not record.get(k)]
        if missing:
            raise DataValidationError(f"training line {line_no}: missing {missing}")
        examples.append(TrainingExample(**{k: record[k] for k in TrainingExample.__dataclass_fields__}))
    return examples


def load_training_files(paths: tuple[Path, ...] | list[Path]) -> list[TrainingExample]:
    return [ex for path in paths for ex in load_training(path)]


def load_evaluation(path: Path) -> list[EvaluationCase]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return [EvaluationCase(**r) for r in records]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files_sha256(paths: tuple[Path, ...] | list[Path]) -> str:
    """One digest over every training file's bytes, in order.

    For a single file this equals `file_sha256`, so adapters trained on the
    supplied data alone keep a valid provenance hash.
    """
    return hashlib.sha256(b"\n--next-file--\n".join(p.read_bytes() for p in paths)).hexdigest()


CITATION_PATTERN = re.compile(r"\[([a-z0-9][a-z0-9-]*)\]")


STOPWORDS = frozenset(
    "a an the is are be can could should may must do does did what how when where which who "
    "to of for in on at after before by with and or my their our it this that still draft reply "
    "customer support".split()
)


def _tokens(text: str) -> set[str]:
    """Content words only, so question boilerplate does not dominate overlap."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def validate_data(
    policies: list[PolicyDocument],
    training: list[TrainingExample],
    evaluation: list[EvaluationCase],
    near_duplicate_threshold: float = 0.5,
) -> ValidationReport:
    """Check the data contracts from the project description.

    Errors block training. Warnings are recorded in the report but do not
    change the supplied data (near-duplicate questions are a known,
    documented within-domain overlap).
    """
    report = ValidationReport()
    known = {d.doc_id for d in policies}

    train_ids = [e.id for e in training]
    for dup in {i for i in train_ids if train_ids.count(i) > 1}:
        report.errors.append(f"duplicate training id: {dup}")

    for ex in training:
        for ref in ex.reference_ids:
            if ref not in known:
                report.errors.append(f"{ex.id}: reference_id '{ref}' is not a knowledge-base document")
        for cited in CITATION_PATTERN.findall(ex.answer):
            if cited not in ex.reference_ids:
                report.errors.append(f"{ex.id}: answer cites '{cited}' outside its reference_ids")
        for cited in CITATION_PATTERN.findall(ex.context):
            if cited not in known:
                report.errors.append(f"{ex.id}: context labels unknown source '{cited}'")

    eval_ids = [c.id for c in evaluation]
    for dup in {i for i in eval_ids if eval_ids.count(i) > 1}:
        report.errors.append(f"duplicate evaluation id: {dup}")
    if set(eval_ids) & set(train_ids):
        report.errors.append(f"ids shared between training and evaluation: {set(eval_ids) & set(train_ids)}")

    for i, case in enumerate(evaluation):
        for other in evaluation[i + 1 :]:
            if (score := jaccard(case.question, other.question)) >= near_duplicate_threshold:
                report.warnings.append(f"{other.id} overlaps evaluation case {case.id} (token Jaccard {score:.2f})")
        for src in case.expected_sources:
            if src not in known:
                report.errors.append(f"{case.id}: expected source '{src}' is not a knowledge-base document")
        if case.should_abstain and case.expected_sources:
            report.errors.append(f"{case.id}: an abstention case must not expect sources")
        if not case.should_abstain and not case.expected_sources:
            report.errors.append(f"{case.id}: a supported case needs at least one expected source")
        for ex in training:
            if case.question.strip().lower() == ex.question.strip().lower():
                report.errors.append(f"{case.id}: question is an exact copy of training example {ex.id}")
            elif (score := jaccard(case.question, ex.question)) >= near_duplicate_threshold:
                report.warnings.append(
                    f"{case.id} overlaps training example {ex.id} (token Jaccard {score:.2f})"
                )
    return report
