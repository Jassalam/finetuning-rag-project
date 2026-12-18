# Fine-Tuning + RAG Project

## Submission: Northstar Hybrid Assistant

My implementation lives in [src/](src/), tests in [tests/](tests/), and the
decision report in [reports/evaluation_report.md](reports/evaluation_report.md).
The reference code in [solution/](solution/) is untouched.

### Architecture

| Module | Responsibility |
| --- | --- |
| [src/data.py](src/data.py) | Load policies, training, and evaluation data; validate IDs, sources, citations, and train/eval separation. |
| [src/retrieval.py](src/retrieval.py) | One chunk per policy paragraph (keeps `doc_id`, `title`, `position`, `text`), MiniLM embeddings, Qdrant local index, top-k search with an evidence threshold. |
| [src/prompts.py](src/prompts.py) | The single prompt format shared by training and both RAG systems (`[source-id] text` context). |
| [src/training.py](src/training.py) | Real PEFT LoRA loop on SmolLM2-Instruct (360M by default), with prompt tokens masked from the loss. Saves the adapter plus a provenance summary. |
| [src/generation.py](src/generation.py) | `base-only`, `rag-base`, and `rag-lora` answer paths. Each result is `answered`, `abstained`, or `rejected`; a reply is served only if it cites at least one retrieved source and invents none. |
| [src/evaluation.py](src/evaluation.py) | Threshold calibration, shared retrieval metrics (recall@k, MRR), and per-system relevance, faithfulness, style, decision accuracy, and latency. Writes the report. |

`rag-base` and `rag-lora` get the same retrieval result object and the same
prompt. The only difference between them is the loaded adapter.

### Commands

```bash
uv run python -m src inspect-data   # validate the three data layers
uv run python -m src index          # build the index, show sample chunks + retrievals
uv run python -m src calibrate      # evidence for MIN_SCORE (no eval cases used)
uv run python -m src train          # real LoRA training -> artifacts/support-lora-adapter/
uv run python -m src ask --system rag-lora "Can support change an address after packing?"
uv run python -m src evaluate       # all systems -> reports/evaluation_report.md
uv run pytest tests                 # 45 tests, no model downloads needed
```

A second held-out set, [data/evaluation/holdout_v2.json](data/evaluation/holdout_v2.json),
has 8 supported and 12 unsupported cases (10 near-domain). It was written after
the first benchmark and before any further tuning. Run it into its own report:

```bash
uv run python -m src evaluate --cases data/evaluation/holdout_v2.json \
  --report reports/holdout_v2_report.md --trace artifacts/holdout_v2_trace.json
```

A third, balanced set, [data/evaluation/holdout_v3.json](data/evaluation/holdout_v3.json)
(15 answerable, 15 unanswerable: scenario questions, yes/no traps, mostly
near-domain unanswerable ones), was written after the contrastive data was
adopted. It informed the switch to SmolLM2-360M. `inspect-data` validates every
`holdout_*.json` file against all training data, including experiments.

A fourth balanced set, [data/evaluation/holdout_v4.json](data/evaluation/holdout_v4.json)
(15 answerable, 15 unanswerable), was written after the 360M switch. It was used
**once**, for the final evaluation of the current system, and changed nothing
([reports/current/holdout_v4.md](reports/current/holdout_v4.md)).

A fifth balanced set, [data/evaluation/holdout_v5.json](data/evaluation/holdout_v5.json)
(15/15), was written before any over-escalation fix was designed. No model
has run on it; it is reserved for one run of a fix that first wins in
development (on v4). The first attempts, a lower threshold and training on real
retrieval contexts, failed in development
([reports/experiments/overescalation_dev.md](reports/experiments/overescalation_dev.md)).
SmolLM2-1.7B-Instruct (revision pinned) then cut development cost on v4 from
0.856 to 0.622 (seed mean, blind labels) by answering rule-application
questions correctly, but it does not yet beat "always escalate" (0.500)
([reports/experiments/v4_1p7b_dev.md](reports/experiments/v4_1p7b_dev.md)).

`evaluate` regenerates only the marked results block of the report, so the
hand-written analysis is preserved. Raw answers go to
`artifacts/evaluation_trace.json`, which Git ignores.

### Configuration Choices

- `MIN_SCORE=0.44` (template default 0.30): the midpoint between training
  policy questions (≥ 0.499) and a separate off-topic calibration set
  (≤ 0.382), in [data/calibration/](data/calibration/).
- `CONTEXT_MIN_SCORE` (optional, empty by default = `MIN_SCORE`): a separate floor
  for context chunks after the top one. Tried in development (gate 0.30,
  context 0.44) and not adopted; see
  [reports/experiments/v4_1p7b_dev.md](reports/experiments/v4_1p7b_dev.md).
- Training data: `data/training/instruction_examples.jsonl` (supplied) +
  `data/training/contrastive_abstention_examples.jsonl` (adopted, see report).
- Base model: `HuggingFaceTB/SmolLM2-360M-Instruct` (revision pinned). 135M is
  still pinned and selectable with `BASE_MODEL`.
- `TOP_K=3`, LoRA rank 8 / alpha 16 / dropout 0.05 on `q_proj`, `v_proj`,
  8 epochs, lr 2e-4, seed 42. Model revisions are pinned in [src/config.py](src/config.py).

### Results And Conclusion

The current system is SmolLM2-360M-Instruct with a LoRA adapter (seed 42), trained on
the supplied examples plus 5 adopted contrastive abstention pairs:

| Current system | Original 14 | holdout_v2 (20) | holdout_v3 (30) | holdout_v4 (30, final) |
| --- | ---: | ---: | ---: | ---: |
| Decision accuracy (`rag-lora`) | 0.571 | 0.850 | 0.667 | 0.567 |
| Cost per case (pre-registered weights) | 0.429 | 0.400 | 0.700 | 0.600 |
| Cost of "always escalate" (post hoc) | 0.714 | 0.400 | 0.500 | 0.500 |
| Unsafe answers served | 0 | 0 | 0 | 0 |
| Answerable questions escalated or rejected | 6 of 10 | 2 of 8 | 7 of 15 | 12 of 15 |
| Baseline RAG decision accuracy (same 360M, no adapter) | 0.357 | 0.400 | 0.233 | 0.167 |

Retrieval is perfect on supported cases in every set (recall@3 = MRR = 1.0). The
360M base model was chosen by a pre-registered, blind, cost-weighted comparison
on holdout_v3 (cost per case 0.856 vs. 1.256 for 135M). It was the first change
that improved answer quality rather than trading coverage for caution.

**Recommendation:** do not deploy it as a time-saver yet. Its proven value is
safety: it served no unsafe answer on any set. On the final, untouched set it did
not beat escalating every question (cost 0.600 vs. 0.500), because it
escalated 12 of 15 answerable questions: 4 blocked by the retrieval threshold
and 7 by the model despite strong evidence. The next step is fixing
over-escalation, judged on a new set (v5) against an always-escalate baseline.
The full history (first adapter, the failed and adopted abstention experiments,
the coverage trade-off, the 360M comparison) and next steps are in
[reports/evaluation_report.md](reports/evaluation_report.md).

---

Use this repository as a **template** for your hybrid language-model
project. Build an assistant for the fictional Northstar customer-support team
that retrieves current policy evidence and uses a locally trained LoRA adapter to produce concise,
evidence-aware replies. Create pull requests in your own copy even if you are
working alone, and use them to track your progress.

This assignment combines the earlier work on
retrieval-augmented generation (RAG),
vector search, and parameter-efficient fine-tuning.
It follows the earlier strategy lesson by turning the selected hybrid pattern
into an assessed implementation with a real local fine-tuning run and a
measured comparison against a baseline RAG system.

## Learning Objectives

By the end of this repository, you should be able to:

- Build a hybrid RAG + LoRA system with a real, locally trained adapter.
- Benchmark the hybrid system against a baseline RAG pipeline on the same
  held-out cases.
- Separate retrieval quality from answer relevance, faithfulness, response
  style, and abstention behavior.
- Decide whether adaptation adds enough value to justify its training,
  deployment, and maintenance cost.

## Learning Path

```mermaid
flowchart LR
    A["Policy sources"] --> B["Chunk, embed, and index"]
    C["Training examples"] --> D["Train LoRA adapter"]
    Q["Held-out question"] --> E["Retrieve current evidence"]
    B --> E
    E --> F["Baseline RAG"]
    E --> G["Hybrid RAG + LoRA"]
    D --> G
    F --> H["Shared evaluation"]
    G --> H
    H --> I["Decision report"]
```

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Scenario, milestones, deliverables, and acceptance checklist. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**data/knowledge_base**](data/knowledge_base/) | Approved support policies the assistant may cite. |
| [**data/training**](data/training/) | Example support replies for training the LoRA adapter. |
| [**data/evaluation**](data/evaluation/) | Labeled questions for benchmarking both systems. |
| [**solution**](solution/README.md) | Runnable reference implementation and tests. Inspect after attempting the project. |
| [**.env.example**](.env.example) | Local model and retrieval configuration template. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-finetuning-rag-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The first training and evaluation runs download the configured public models from the [Hugging Face Hub](https://huggingface.co/docs/hub/index). The reference solution uses local Sentence Transformers embeddings, Qdrant local mode, and SmolLM2 with PEFT. The default base and embedding model revisions are pinned. Set `BASE_MODEL_REVISION` or `EMBEDDING_REVISION` explicitly when changing models. No hosted service or API key is required. Keep generated adapters, vector storage, and evaluation traces out of Git.

---

### 5. Set Up Environment Variables

Copy the default local model and retrieval settings:

```bash
cp .env.example .env
```

The reference solution runs locally without a hosted API key. Keep the default settings for your first run; `.env` lets you change them later.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Select the Python interpreter in `.venv/` created by `uv sync`. Run the [reference solution commands](solution/README.md#run-the-reference-workflow) from the project root.

## Required Deliverables

Your repository must include:

- reproducible policy ingestion, chunking, embedding, indexing, and retrieval,
- a real local LoRA training command and saved adapter configuration,
- baseline RAG and hybrid RAG + LoRA answer paths using the same retriever,
- citation validation and abstention when evidence is unsupported,
- evaluation code that reports retrieval quality separately from answer
  relevance, faithfulness, style compliance, and decision accuracy,
- `reports/evaluation_report.md` with a per-case comparison, failure analysis,
  threshold decision, and prioritized next experiments,
- tests covering data contracts, retrieval metadata, unsupported questions,
  citations, and report generation,
- a concise README explaining architecture, commands, and conclusions.

## References & Further Reading

- [Hugging Face Causal Language Modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas Metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
