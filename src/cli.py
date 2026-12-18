"""Command-line entry point: `uv run python -m src <command>`."""

from __future__ import annotations

import json
import time
from pathlib import Path

import click

from .config import PROJECT_ROOT, Settings
from .data import load_evaluation, load_policies, load_training_files, validate_data
from .prompts import ABSTAIN_MARKER
from .evaluation import (
    Calibration,
    render_results,
    score_answer,
    score_retrieval,
    write_report,
    write_trace,
)
from .generation import SYSTEMS, HFGenerator, answer_question
from .retrieval import PolicyIndex, SentenceTransformerEmbedder, chunk_documents


def _build_index(settings: Settings) -> PolicyIndex:
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    index = PolicyIndex(embedder, settings.storage_path)
    index.build(chunk_documents(load_policies(settings.knowledge_base_dir)))
    return index


def _calibrate(settings: Settings, index: PolicyIndex) -> Calibration:
    # Style-only examples (rewrite tasks) and abstention examples are not
    # answerable policy questions, so they are not evidence of what a
    # supported query scores.
    training = [
        e
        for e in load_training_files(settings.training_files)
        if e.reference_ids != ["response-style"] and ABSTAIN_MARKER not in e.answer.lower()
    ]
    unsupported = json.loads(settings.calibration_file.read_text(encoding="utf-8"))["unsupported"]
    top = lambda q: index.search(q, 1, settings.min_score).top_score  # noqa: E731
    return Calibration([top(e.question) for e in training], [top(q) for q in unsupported])


@click.group()
def main() -> None:
    """Northstar hybrid RAG + LoRA support assistant."""


@main.command("inspect-data")
def inspect_data() -> None:
    """Validate policies, training examples, and evaluation cases."""
    s = Settings.from_env()
    policies = load_policies(s.knowledge_base_dir)
    training = load_training_files(s.training_files)
    evaluation = load_evaluation(s.evaluation_file)
    holdout_files = sorted(s.evaluation_file.parent.glob("holdout_*.json"))
    holdouts = {f.name: load_evaluation(f) for f in holdout_files}
    holdout = [c for cases in holdouts.values() for c in cases]
    # Experiment data is validated too, so no held-out case leaks into any training run.
    experiments = sorted((s.knowledge_base_dir.parent / "experiments").glob("*.jsonl"))
    extra = [e for e in load_training_files(experiments) if e.id not in {t.id for t in training}]
    report = validate_data(policies, training + extra, evaluation + holdout)
    click.echo(f"policies: {len(policies)} ({', '.join(p.doc_id for p in policies)})")
    abstain = sum(ABSTAIN_MARKER in e.answer.lower() for e in training)
    click.echo(f"training examples: {len(training)} ({abstain} abstention) from {[p.name for p in s.training_files]}")
    for name, cases in ((s.evaluation_file.name, evaluation), *holdouts.items()):
        supported = sum(not c.should_abstain for c in cases)
        click.echo(f"{name}: {len(cases)} cases ({supported} supported, {len(cases) - supported} abstain)")
    click.echo(f"experiment training examples checked: {len(extra)}")
    for w in report.warnings:
        click.echo(f"WARNING: {w}")
    for e in report.errors:
        click.echo(f"ERROR: {e}", err=True)
    if not report.ok:
        raise SystemExit(1)
    click.echo("data contracts OK")


@main.command("index")
@click.option("--query", "-q", multiple=True, help="Optional queries to try against the index.")
def index_cmd(query: tuple[str, ...]) -> None:
    """Chunk, embed, and index the policies; print sample chunks and retrievals."""
    s = Settings.from_env()
    chunks = chunk_documents(load_policies(s.knowledge_base_dir))
    index = _build_index(s)
    click.echo(f"indexed {len(chunks)} chunks with {index.embedder.name}")
    for c in chunks[:3]:
        click.echo(f"  {c.chunk_id:<22} title={c.title!r}  text={c.text[:70]!r}…")
    for q in query or (
        "Can support change an address after the warehouse packed an order?",
        "Where can I find next week's cafeteria menu?",
    ):
        r = index.search(q, s.top_k, s.min_score, s.context_min_score)
        click.echo(f"\nQ: {q}\n  supported={r.supported} (threshold {s.min_score})")
        for h in r.hits:
            click.echo(f"  {h.score:.3f}  {h.chunk.chunk_id:<22} {h.chunk.text[:70]}…")


@main.command()
def calibrate() -> None:
    """Show the score evidence for MIN_SCORE (training + calibration questions only)."""
    s = Settings.from_env()
    cal = _calibrate(s, _build_index(s))
    click.echo(json.dumps(cal.summary(), indent=2))


@main.command()
def train() -> None:
    """Train the LoRA adapter (real optimization loop) and save it."""
    from .training import train_adapter

    s = Settings.from_env()
    report = validate_data(
        load_policies(s.knowledge_base_dir), load_training_files(s.training_files), load_evaluation(s.evaluation_file)
    )
    if not report.ok:
        raise click.ClickException("data validation failed; run inspect-data")
    train_adapter(s, log=click.echo)


@main.command()
@click.argument("question")
@click.option("--system", type=click.Choice(SYSTEMS), default="rag-lora", show_default=True)
def ask(question: str, system: str) -> None:
    """Answer one question with one system."""
    s = Settings.from_env()
    index = None if system == "base-only" else _build_index(s)
    generator = HFGenerator(s, use_adapter=system == "rag-lora")
    a = answer_question(question, system, generator, index=index, settings=s)
    click.echo(f"system:    {a.system}")
    click.echo(f"outcome:   {a.outcome} ({a.reason})")
    if a.top_score is not None:
        click.echo(f"retrieved: {', '.join(a.retrieved_sources) or '-'}  (top score {a.top_score:.3f})")
    click.echo(f"answer:    {a.text or '-'}")
    if a.outcome == "rejected":
        click.echo(f"raw (not served): {a.raw_text}")
    click.echo(f"latency:   {a.latency_seconds:.2f}s")


@main.command()
@click.option(
    "--cases",
    type=click.Path(path_type=Path, exists=True),
    default=None,
    help="Evaluation cases JSON (default: data/evaluation/cases.json).",
)
@click.option(
    "--report",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "reports" / "evaluation_report.md",
    show_default=True,
)
@click.option(
    "--trace",
    type=click.Path(path_type=Path),
    default=PROJECT_ROOT / "artifacts" / "evaluation_trace.json",
    show_default=True,
)
def evaluate(cases: Path | None, report: Path, trace: Path) -> None:
    """Run all three systems on the held-out cases and update the report."""
    from .training import load_training_summary

    s = Settings.from_env()
    cases_path = (cases or s.evaluation_file).resolve()
    cases = load_evaluation(cases_path)
    training_summary = load_training_summary(s)  # fail early if adapter is missing/stale

    index = _build_index(s)
    calibration = _calibrate(s, index)

    t0 = time.perf_counter()
    retrievals = {c.id: index.search(c.question, s.top_k, s.min_score, s.context_min_score) for c in cases}
    retrieval_latency = (time.perf_counter() - t0) / len(cases)
    retrieval_scores = [score_retrieval(c, retrievals[c.id]) for c in cases]

    answer_scores = {}
    for use_adapter, systems in ((False, ("base-only", "rag-base")), (True, ("rag-lora",))):
        generator = HFGenerator(s, use_adapter=use_adapter)
        generator.generate([{"role": "user", "content": "warm-up"}])  # exclude device warm-up from latency
        for system in systems:
            click.echo(f"running {system}…")
            answer_scores[system] = [
                score_answer(c, answer_question(c.question, system, generator, retrieval=retrievals[c.id]))
                for c in cases
            ]

    config = {
        "Cases": f"{cases_path.relative_to(PROJECT_ROOT)} ({len(cases)} cases)",
        "Base model": s.base_model,
        "Base revision": s.base_model_revision,
        "Adapter path": s.adapter_path.relative_to(PROJECT_ROOT),
        "Embedding model": s.embedding_model,
        "Embedding revision": s.embedding_revision,
        "Vector store": "Qdrant local mode (in-memory), cosine distance, one point per paragraph chunk",
        "TOP_K": s.top_k,
        "MIN_SCORE": s.min_score,
        **({"CONTEXT_MIN_SCORE": s.context_min_score} if s.context_min_score is not None else {}),
        "Decoding": f"greedy, max_new_tokens={s.max_new_tokens}, prompt limit {s.max_sequence_length} tokens",
        "Mean retrieval latency (s, shared)": f"{retrieval_latency:.3f}",
        "Answer latency": "generation + citation validation only (retrieval shared and excluded)",
    }
    generated = render_results(config, training_summary, calibration, retrieval_scores, answer_scores)
    write_report(report, generated)
    write_trace(trace, retrieval_scores, answer_scores)
    click.echo(f"report: {report}\ntrace:  {trace}")
