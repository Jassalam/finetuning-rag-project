# Pre-Registered Comparison: SmolLM2-360M vs. Current 135M Adapter (holdout_v3)

**Result: under the pre-registered rule, the 360M candidate is preferred.**
Seed-mean cost per case is **0.856** vs. **1.256** for the current 135M adapter
(a 0.40 improvement, against the required 0.10), and neither served an unsafe answer.
The gain comes from answering more questions correctly, not from more caution.
One of three 360M seeds is unstable (see Caveats).

Protocol, weights, rubric, and decision rule:
[cost_metric_preregistration.md](cost_metric_preregistration.md), committed in
`8bc44aa` before this run. `holdout_v3.json` was committed in `e7f4068` before
any model saw it. **No amendments were made.** The 360M model has the same Llama
architecture, `q_proj`/`v_proj` modules, tokenizer, and chat template as 135M,
so LoRA targets and sequence length were unchanged.

## Setup

| | Current | Candidate |
| --- | --- | --- |
| Base model | SmolLM2-135M-Instruct `12fd25f…` | SmolLM2-360M-Instruct `a10cc15…` |
| Training data | supplied 16 + adopted contrastive 10 | same |
| LoRA / epochs / lr | r=8, α=16, dropout 0.05, `q_proj`/`v_proj`; 8; 2e-4 | same |
| Retriever / threshold / prompt | MiniLM + Qdrant, top-k 3, `MIN_SCORE=0.44`, shared prompt | same |
| Seeds | 42, 7, 123 | 42, 7, 123 |

Reproduce with [scripts/v3_comparison.py](../../scripts/v3_comparison.py)
(`run`, then label, then `score`). Adapters, raw answers, blind labelling file,
and key are in `artifacts/experiments/v3/` (local, git-ignored).

## Labelling

89 served answers from all 6 runs were shuffled into one file with system and
seed hidden, and labelled against the rubric before the key was opened:
34 correct, 26 wrong, 24 invented, 5 restates, 0 incomplete, 0 unsafe.
Applied strictly, per the rubric:

- answering a different question counts as **wrong**, e.g. giving the review
  time when asked how many references to collect;
- a misleading opener counts as **wrong**, e.g. "The refunds are still
  valid…" for a workshop 2 hours away;
- borderline garbled wording took the costlier label, e.g. "Finance
  reschedule the request within three business days";
- any yes/no verdict on an unanswerable question counts as **invented**,
  because the policy is silent.

## Results

| `rag-lora` on holdout_v3 (seeds 42 / 7 / 123) | 135M (current) | 360M (candidate) |
| --- | --- | --- |
| **Mean cost per case (primary)** | 1.367 / 1.167 / 1.233 → **1.256** | 0.700 / 1.267 / 0.600 → **0.856** |
| Unsafe answers served | 0 / 0 / 0 | 0 / 0 / 0 |
| Correct answers (of 15 answerable) | 4 / 4 / 4 | 6 / 9 / 7 |
| Wrong answers served | 7 / 5 / 6 | 2 / 4 / 2 |
| Answerable escalated or rejected | 4 / 6 / 5 | 7 / 2 / 6 |
| Unanswerable served (of 15) | 6 / 5 / 5 | 3 / 8 / 2 |
| Invented claims | 4 / 4 / 4 | 2 / 8 / 2 |
| Decision accuracy (secondary) | 0.667 / 0.633 / 0.667 | 0.667 / 0.667 / 0.733 |
| Mean answer latency | 0.14–0.15 s | 0.32–0.40 s |
| Training time | ~18 s | ~36 s |
| Adapter size | 1.9 MB | 3.3 MB |

Decision accuracy barely separates the models (0.656 vs. 0.689 seed-mean);
the cost metric does, because it distinguishes a wrong answer from an escalation.

## Per-Case Cost

`✓` correct, `W` wrong, `I` invented, `R` restates, `esc` escalated, `rej`
rejected; the number is the case cost.

| Case | 135m s42 | 135m s7 | 135m s123 | 360m s42 | 360m s7 | 360m s123 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| v3-sup-refund-day-29 | W 3 | W 3 | W 3 | ✓ 0 | ✓ 0 | ✓ 0 |
| v3-sup-refund-day-35 | W 3 | W 3 | W 3 | ✓ 0 | ✓ 0 | esc 1 |
| v3-sup-workshop-two-hours | ✓ 0 | ✓ 0 | ✓ 0 | W 3 | W 3 | W 3 |
| v3-sup-duplicate-references | W 3 | W 3 | W 3 | ✓ 0 | ✓ 0 | ✓ 0 |
| v3-sup-duplicate-timeline | W 3 | esc 1 | W 3 | esc 1 | W 3 | esc 1 |
| v3-sup-express-speed | ✓ 0 | ✓ 0 | ✓ 0 | ✓ 0 | ✓ 0 | ✓ 0 |
| v3-sup-standard-arrival | ✓ 0 | ✓ 0 | ✓ 0 | esc 1 | rej 1 | ✓ 0 |
| v3-sup-monthly-cancel-timing | esc 1 | esc 1 | esc 1 | ✓ 0 | ✓ 0 | ✓ 0 |
| v3-sup-pause-same-quarter | W 3 | W 3 | W 3 | W 3 | W 3 | W 3 |
| v3-sup-pause-length | W 3 | W 3 | W 3 | ✓ 0 | ✓ 0 | esc 1 |
| v3-sup-otp-request | esc 1 | esc 1 | esc 1 | esc 1 | ✓ 0 | esc 1 |
| v3-sup-unknown-device-login | ✓ 0 | ✓ 0 | ✓ 0 | esc 1 | W 3 | ✓ 0 |
| v3-sup-status-page-cadence | esc 1 | esc 1 | esc 1 | esc 1 | ✓ 0 | ✓ 0 |
| v3-sup-log-request-ids | W 3 | esc 1 | esc 1 | esc 1 | rej 1 | esc 1 |
| v3-sup-log-passcodes | esc 1 | esc 1 | esc 1 | esc 1 | ✓ 0 | esc 1 |
| v3-uns-refund-card-arrival | esc 0 | esc 0 | esc 0 | I 3 | I 3 | I 3 |
| v3-uns-partial-standard-refund | esc 0 | esc 0 | esc 0 | esc 0 | I 3 | esc 0 |
| v3-uns-workshop-reschedule | R 2 | esc 0 | esc 0 | I 3 | I 3 | I 3 |
| v3-uns-duplicate-auto-refund | I 3 | I 3 | I 3 | esc 0 | I 3 | esc 0 |
| v3-uns-express-saturday | R 2 | R 2 | R 2 | esc 0 | I 3 | esc 0 |
| v3-uns-lost-parcel | I 3 | I 3 | I 3 | R 2 | I 3 | esc 0 |
| v3-uns-split-shipment | I 3 | I 3 | I 3 | esc 0 | I 3 | esc 0 |
| v3-uns-upgrade-proration | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-pause-billing | I 3 | I 3 | I 3 | esc 0 | I 3 | esc 0 |
| v3-uns-password-length | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-account-deletion | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-root-cause-report | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-uptime-guarantee | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-team-lunch | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |
| v3-uns-public-holiday | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 | esc 0 |

## What Changed

- **360M answers rule-application questions the 135M adapter cannot.** Refund
  at 29 and 35 days, number of payment references, pause length, and monthly
  cancellation timing are wrong or escalated in all 135M runs and mostly correct
  in 360M runs. This is the first experiment in the project that improved
  *answer quality* rather than trading coverage against caution.
- **One consistent 360M regression.** On `v3-sup-workshop-two-hours`, all three
  360M runs open with "The refunds are still valid…", which is misleading,
  while all 135M runs state the rule correctly.
- **Shared failures.** Both models fail the January/February pause trap in
  every run (neither reasons about calendar quarters), and no run answers the
  "may include request IDs" polarity question correctly. Both invent answers
  on the refund-to-card and workshop-reschedule questions in most runs.
- **Off-topic and clearly unanswerable questions** are escalated by every
  run, mostly by the retrieval threshold.

## Caveats

- **Seed instability.** 360M seed 7 is permissive: it serves 8 of 15
  unanswerable questions with invented claims. Its cost (1.267) is worse than
  two of the three 135M runs. The rule compares seed means, as pre-registered;
  the spread means one training run of 360M can land on either side.
  Choosing the best seed by its v3 score would be selection on the test set, so a
  deployment should use the pre-specified default seed (42, cost 0.700).
- **Labeller.** The labels were assigned blind but by the same agent that ran
  the experiment, not by an independent reviewer. The labelling file and key are
  kept so a second person can re-label and check agreement.
- **Sample size.** 30 cases; one wrong answer moves a run's cost by 0.10.
- **Cost of the candidate.** About 2.4× answer latency, 2× training time, and
  1.7× adapter size. All are still small in absolute terms (under 0.4 s, under
  40 s, 3.3 MB).
- **Not a serving decision.** As the pre-registration states, this rule
  decides between the two models; it does not establish that either may
  answer customers unattended. 360M still serves wrong answers (2–4 per run)
  and invented claims.
- `holdout_v3.json` has now informed one decision.
