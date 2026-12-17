# Experiment 3 (failed in development): Fixing Over-Escalation

**Result: not taken to holdout_v5.** Neither lever reduced over-escalation
without making the system worse on development data. Lowering the retrieval
threshold lets through questions the model then answers badly. Training on
realistic three-chunk contexts made the model answer more, but its extra
answers were mostly wrong, sometimes unsafe. On v4 most of the current
system's escalations look like justified caution: when the 360M model does
answer those questions, it is usually wrong.

## Setup And Integrity

- [holdout_v5.json](../../data/evaluation/holdout_v5.json) (15 answerable,
  15 unanswerable) was written **before** any fix was designed and has not been
  run by any model. It is reserved for a fix that wins in development.
- Development data only: holdout_v4 (already spent on the final evaluation)
  and the calibration questions. The script
  [scripts/overescalation_dev.py](../../scripts/overescalation_dev.py) never
  reads v5.
- Development outcomes below were labelled by me, **unblind**, with the
  pre-registered cost weights. They are rough and only meant to decide whether
  a candidate deserves a v5 run.

## Lever 1: The Retrieval Threshold

v4 showed 4 answerable questions blocked by `MIN_SCORE=0.44`. I wrote 22
casually worded answerable questions and 10 more off-topic ones for
calibration (added to
[data/calibration/threshold_questions.json](../../data/calibration/threshold_questions.json)).

| Calibration group | n | Top-score range |
| --- | ---: | --- |
| Casually worded answerable questions | 22 | 0.291 – 0.698 |
| Off-topic questions | 20 | 0.083 – 0.382 |

The groups overlap, so no threshold separates them: keeping 20 of 22 paraphrases
needs a cutoff near 0.29, which lets through the top off-topic questions.

The real question is what the model does with what the threshold lets
through. With the threshold off (`MIN_SCORE=0.0`), the **current** adapter:

- served made-up answers to 6 of 20 off-topic questions (e.g. "The next team
  offsite is planned for [renewal_date]") and 2 more were rejected;
- served 4 more unanswerable v4 questions, including "The warehouse does not
  pack orders on Sundays";
- answered the 4 threshold-blocked answerable v4 questions mostly badly (a
  pause question answered with cancellation policy; a pasted password
  answered with the upload portal).

**Decision: keep `MIN_SCORE=0.44`.** The threshold is a crude but useful
off-topic filter; the extra 10 off-topic questions leave the suggested value
unchanged (`calibrate` still gives 0.44). The paraphrases are recorded but not
used to set it.

## Lever 2: Training On Realistic Contexts

**Hypothesis:** training contexts hold one policy paragraph (plus a style
note), while at answer time the model sees three retrieved chunks from
different policies. The mismatch might make it escalate when the evidence is
there.

**Data:** 21 new examples in
[data/experiments/retrieved_context_examples.jsonl](../../data/experiments/retrieved_context_examples.jsonl):
casually worded questions whose context is the **real top-3 retrieval**
output, 16 answerable and 5 escalation targets. That keeps the abstention
share at about 23%, as in the adopted data, so only the context format
changes. They pass the near-duplicate checks against all held-out sets,
including v5. The same person wrote v5 and this data, which is a
residual risk if the candidate ever reaches v5.

**Development result on v4** (rag-lora, `MIN_SCORE=0.44`; current system for
reference):

| v4, rough unblind labels | Current (seed 42) | Candidate seed 42 | seed 7 | seed 123 |
| --- | ---: | ---: | ---: | ---: |
| Answerable served (of 15) | 3 | 9 | 4 | 11 |
| … of which wrong, incomplete or unsafe | 1 | ~6 | 1 | ~7 |
| Unanswerable served (of 15) | 1 | 3 | 1 | 6 |
| Off-topic calibration questions served (of 20) | 0 | 0 | 0 | 0 |
| Rough cost per case | 0.600 (blind) | ~1.00 | ~0.57 | ~1.27 |

The candidate's seed-mean is ≈0.95, far worse than the current system.
Typical new errors:

- "A workshop starts in 30 hours" → "No. Workshop tickets are refundable only
  until 24 hours before…" (all three seeds; the rule is retrieved and quoted,
  but applied backwards);
- "Must status updates keep being published?" → "No. Status updates must be
  stopped until recovery" (unsafe);
- "Can a diagnostic log keep its timestamps?" → "No, diagnostic logs must not
  include timestamps";
- unanswerable "Can customers request the internal incident timeline?" →
  "Yes… at least every 30 minutes".

**Decision: not adopted, not run on v5.** The data stays in `data/experiments/`
and is used only via `TRAINING_FILES` or `EXTRA_TRAINING_FILES`.

## What This Shows

- **The escalations are mostly not a format problem.** Removing the mismatch
  makes the model answer, but it cannot reliably apply a retrieved rule to a
  scenario (thresholds such as 24 hours vs. 30 hours, yes/no polarity).
- **Under the project's weights**, answering an answerable question pays only
  if the answer is right more than two times in three (wrong costs 3,
  escalating costs 1). The candidate was right about one time in three.
- **Seed variance is large** (4 to 11 answerable questions served), as it was
  for 360M seed 7 on v3. Any future candidate needs several seeds before v5.
- **The next lever is model capability**, not more data: a larger base model
  (e.g. SmolLM2-1.7B-Instruct), or deterministic rule checks for the numeric
  thresholds. A candidate should beat the current system on v4 across seeds
  before it is pre-registered and run once on v5.
