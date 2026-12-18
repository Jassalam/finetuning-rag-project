# Experiment 4 (development): SmolLM2-1.7B On holdout_v4

**Result: the larger model fixes most of the over-escalation on answerable
questions, but it does not yet beat "always escalate".** With the same data,
threshold, and prompt, SmolLM2-1.7B-Instruct lowered seed-mean cost from
0.856 to **0.622** and beat 360M in every seed. Its served answerable replies
are right about three times in four, above the two-in-three break-even. Its
remaining costs are invented answers to unanswerable questions, which vary by
seed, and the 4 answerable questions the threshold blocks before any model
sees them. Development evidence only; holdout_v5 is untouched.

## Setup

- **Data:** holdout_v4, already spent on the final evaluation, so this is
  development evidence, not a test. holdout_v5 was not read
  ([scripts/v4_1p7b_dev.py](../../scripts/v4_1p7b_dev.py)).
- **Runs:** 360M (current, the v3-comparison adapters; seed 42 is the main
  adapter) and SmolLM2-1.7B-Instruct (revision `31b70e2…`, pinned in
  `src/config.py`), each with seeds 42, 7 and 123. Same training data
  (supplied + contrastive pairs), LoRA settings, epochs, `MIN_SCORE=0.44` and
  prompt.
- **Labels:** all 59 served answers from the six runs were shuffled into one
  file with model and seed hidden, then labelled with the pre-registered
  rubric and weights before unblinding. One labeller (me).
- **Consistency check:** 360M seed 42 is the same adapter as the v4 final
  evaluation. Labelled blind again, it scored exactly the same cost (0.600).

## Results (pre-registered weights; lower is better)

| holdout_v4 (30 cases) | 360M (42 / 7 / 123) | 1.7B (42 / 7 / 123) |
| --- | --- | --- |
| **Cost per case** | 0.600 / 1.167 / 0.800 → **0.856** | 0.467 / 0.767 / 0.633 → **0.622** |
| Unsafe answers | 0 / 1 / 0 | 0 / 0 / 0 |
| Answerable served (of 15) | 3 / 8 / 4 | 8 / 9 / 9 |
| … correct | 2 / 6 / 0 | 6 / 7 / 7 |
| … incomplete / wrong | 0+1 / 0+1 / 1+3 | 1+1 / 1+1 / 1+1 |
| Unanswerable served (of 15) | 1 / 7 / 1 | 1 / 5 / 3 |
| Mean answer latency | ~0.27 s | ~1.4 s |
| Training time / adapter | ~36 s / 3.3 MB | 2–3 min / 6.3 MB |
| "Always escalate" | 0.500 | 0.500 |

Seed-matched, 1.7B is cheaper in all three seeds. Only 1.7B seed 42 (0.467)
beats "always escalate"; the seed-mean (0.622) does not.

## Where The Difference Comes From

| Question (v4) | 360M, 3 seeds | 1.7B, 3 seeds |
| --- | --- | --- |
| Monthly subscriber cancels mid-cycle: lose access now? | esc / esc / esc | correct ×3 |
| Can the customer choose the pause start date? | esc / correct / esc | correct ×3 |
| Suggest MFA after a suspicious login? | esc / correct / esc | correct ×3 |
| Outage ongoing: keep publishing updates? | esc / **unsafe** / esc | correct ×3 |
| Workshop in 30 hours: refundable? | correct / rej / wrong | correct ×3 |
| Does pausing push back the annual renewal? (unanswerable) | invented / invented / esc | **invented ×3** |
| Same-day duplicates: can finance skip the invoice check? (unanswerable) | esc / restates / esc | esc / invented / invented |
| 4 answerable questions below the threshold | blocked ×3 | blocked ×3 |

- **The escalations 1.7B removes are the rule-application questions**
  (yes/no, threshold arithmetic) that the 360M model could not do reliably,
  which Experiment 3 identified as the real limit.
- **Its new failure is confident invention** on unanswerable questions that
  sit next to a real rule ("No, pausing does not push back its renewal date").
  How often depends strongly on the seed (1 to 5 of 15).
- **The threshold now costs as much as the model's mistakes:** the same 4
  blocked answerable questions add 0.133 to every run's cost. Experiment 3
  kept the threshold because 360M answered those questions badly; whether
  1.7B answers them well is untested.

## Decision

**Not adopted yet, and not run on v5.** The bar set after the final
evaluation is to beat both the current system and "always escalate"; 1.7B
clears the first but not the second (seed-mean). Next, still on v4 or new
development questions, never v5:

1. **1.7B with a lower threshold** (e.g. 0.30): does it answer the 4 blocked
   questions correctly while still escalating off-topic ones?
2. **More contrastive pairs for "adjacent rule" traps** (like pause →
   renewal), to cut the invented answers without losing the new coverage.
3. **Seed robustness:** seed-to-seed cost ranges 0.47–0.77. Either use more
   seeds or train with a more stable setup before pre-registering.

If a 1.7B configuration beats 0.500 on v4 across seeds, pre-register it
against the current system and "always escalate", and run it once on v5.

Costs: answers are ~5× slower (~1.4 s on MPS), training takes 2–3 minutes,
and the base model is 3.4 GB instead of 0.7 GB.

## Experiment 5 (development): 1.7B With A Lower Threshold

**Result: worse. Seed-mean cost rose from 0.622 to 0.911.** Admitting the
blocked questions was roughly cost-neutral. The damage came from the same
change admitting weaker chunks into the context of questions that already
passed.

**Setup:** the three Experiment 4 adapters, unchanged, with
`MIN_SCORE=0.30` ([scripts/v4_1p7b_threshold.py](../../scripts/v4_1p7b_threshold.py)).
The value was fixed **before** the run from calibration data only: it keeps 20
of 22 casually worded answerable calibration questions and admits 2 of 20
off-topic ones. Every v4 case was re-answered. 17 answers were word for word the
same as in Experiment 4 and kept their blind labels; the 35 new texts were
labelled blind (seed hidden, shuffled). pause-march-april (0.287) stays
blocked.

| holdout_v4, 1.7B | MIN_SCORE 0.44 (Exp. 4) | MIN_SCORE 0.30 |
| --- | --- | --- |
| **Cost per case (42 / 7 / 123)** | 0.467 / 0.767 / 0.633 → **0.622** | 0.500 / 1.167 / 1.067 → **0.911** |
| Answerable served / correct | 8/6, 9/7, 9/7 | 13/12, 12/6, 12/8 |
| Wrong + unsafe served | 1, 1, 1 | 0, 5, 5 |
| Unanswerable served | 1 / 5 / 3 | 4 / 6 / 5 |
| Off-topic calibration served (of 20) | 0 (all blocked) | 1 / 1 / 1 (2 pass the threshold) |

**Where the cost change comes from** (cost points per seed, 42 / 7 / 123):

| Cases | Change |
| --- | --- |
| The 6 newly admitted v4 questions (3 answerable, 3 unanswerable) | +1 / +4 / −2 |
| The 24 questions that already passed, now with extra 0.30–0.44 chunks in context | +0 / +8 / +15 |

- **Admitting the blocked questions works about as hoped:** 1.7B answered 5
  of the 9 newly reachable answerable cases correctly ("Packing finished an hour
  ago" → "No… the agent cannot change the address now" in every seed), but
  also invented 2 answers to newly reachable unanswerable questions.
- **The extra weak chunks hurt.** Examples: "Is it fine to keep
  timestamps?" → "Yes, publish status updates at least every 30 minutes";
  "Can support verify identity with a security question?" → "Yes, support can
  verify…" (unsafe); "Can a refund go to a different account?" → "Yes, the
  approved refund returns to the original payment method".
- **Seed 42 improved to 0.500 (tied with "always escalate"); seeds 7 and 123
  got much worse.** Seed variance remains the dominant uncertainty.

**Decision:** keep `MIN_SCORE=0.44`; not run on v5. The result points to a
design fix rather than a different number. In this code one threshold both
decides *whether* to answer and *which chunks* the model sees
(`RetrievalResult.evidence`). A next development step would separate the two:
a lower gate for answering (0.30), while context keeps only the top chunk plus
others above 0.44. It needs no retraining, only one more development run on v4.

## Experiment 6 (development): Separate Answer Gate And Context Filter

**Result: the separation works as designed, but it does not help. Seed-mean
cost 0.856, against 0.622 with the single 0.44 threshold.** Questions above
0.44 now get exactly their Experiment 4 answers. The newly admitted
low-scoring questions are answered worse with a single chunk than they were
with the extra context in Experiment 5.

**Change:** a new optional setting `CONTEXT_MIN_SCORE` (`src/config.py`,
`RetrievalResult.evidence`). `MIN_SCORE` decides whether to answer (the top
chunk must reach it). The context is the top chunk plus every other top-k
chunk at or above `CONTEXT_MIN_SCORE`. Left empty, it equals `MIN_SCORE`, so
default behaviour is unchanged; two new tests cover both cases.

**Run:** the three Experiment 4 adapters with gate 0.30 (the Experiment 5 value,
fixed from calibration data) and context floor 0.44 (the existing threshold),
both chosen before the run (`scripts/v4_1p7b_threshold.py run gate030`). 37 of
45 served answers were word for word the same as in Experiments 4 or 5 and kept
their blind labels; 8 new ones were labelled blind.

| holdout_v4, 1.7B (42 / 7 / 123) | Cost per case | Seed mean |
| --- | --- | ---: |
| Exp. 4: one threshold, 0.44 | 0.467 / 0.767 / 0.633 | **0.622** |
| Exp. 5: one threshold, 0.30 | 0.500 / 1.167 / 1.067 | 0.911 |
| Exp. 6: gate 0.30, context 0.44 | 0.600 / 1.100 / 0.867 | 0.856 |
| "Always escalate" | 0.500 | 0.500 |

- **Already-passing questions:** 63 of 63 answers identical to Experiment 4,
  as intended.
- **Newly admitted questions, now with only the top chunk:**
  - "Packing finished an hour ago, may the agent edit the address?" was correct
    in every seed in Experiment 5. Here every seed says "No" but adds that the
    carrier can change the delivery address. The policy only allows requesting
    "an available delivery option", so under the borderline rule these are
    labelled wrong.
  - "A customer pastes their password, should support use it?": "Ask for it
    securely using the secure request link" (unsafe, seed 123) and an invented
    alternative contact (wrong, seed 42).
  - 3 more invented or restated answers on unanswerable questions.
- **Sensitivity:** if the three packing answers were labelled correct instead,
  the seed mean would be ≈0.76, still worse than 0.622.

**Decision:** keep a single `MIN_SCORE=0.44` (`CONTEXT_MIN_SCORE` empty). The
setting stays in the code as an option, since it is backward compatible and
tested.

## Where This Leaves The Threshold

Across Experiments 3, 5 and 6, admitting the 4 low-scoring answerable v4
questions has never paid for itself. With 360M they were answered badly. With
1.7B they are answered well only when weaker chunks are also in context, and
those chunks damage other answers. The cost of the 4 blocked questions
(0.133 per case) is best treated as a known retrieval limit: casual wording
scores low with MiniLM. Fixing it belongs to retrieval (for example query
rewriting, a stronger embedding model, or hybrid keyword search), not the
threshold. The best development configuration is still 1.7B with
`MIN_SCORE=0.44` (0.622), which does not beat "always escalate" (0.500);
v5 stays untouched.
