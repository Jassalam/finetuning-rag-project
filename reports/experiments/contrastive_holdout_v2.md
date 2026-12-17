# Experiment 2: Contrastive Abstention Data, Judged On The Second Held-Out Set

**Result: a modest, mostly safety-related improvement. Too small to trust from one run.**
`rag-lora` decision accuracy on the 20 unseen cases rises from 0.550 to
**0.650**. The model abstains on its own for the first time (3 cases), and it
no longer serves the policy-reversing card-details answer. It still answers
3 of 10 near-domain unsupported questions, and its served answers are often
muddled. The gain is 2 net cases out of 20, from one training seed.

## Setup

- **Data:** the supplied 16 examples plus 5 contrastive pairs in
  [data/experiments/contrastive_abstention_examples.jsonl](../../data/experiments/contrastive_abstention_examples.jsonl).
  Each pair uses one policy paragraph as context twice, once with a question it answers (cited
  reply) and once with a question it does not (escalation reply).
  Abstention targets: 6 of 26 (23%), versus 13 of 28 in the failed Experiment 1.
- **Separation:** the pairs avoid every fact and topic tested by
  `holdout_v2.json`. One answerable question that near-copied original case
  `eval-outage-updates` was reworded before training. `inspect-data` passes.
- **Held constant:** base model, LoRA settings, 8 epochs, lr, seed 42,
  retriever, `MIN_SCORE=0.44`, prompt, rubric. Training loss 1.29 → 0.29.
- **Reproduce:**
  `EXTRA_TRAINING_FILES=data/experiments/contrastive_abstention_examples.jsonl ADAPTER_PATH=artifacts/experiments/contrastive-adapter`
  for `train` and `evaluate --cases data/evaluation/holdout_v2.json`.

_The generated block below covers all three systems. Only `rag-lora` uses the
contrastive adapter; `base-only` and `rag-base` match the baseline run._

<!-- BEGIN GENERATED RESULTS -->

## Configuration

- Cases: `data/evaluation/holdout_v2.json (20 cases)`
- Base model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Base revision: `12fd25f77366fa6b3b4b768ec3050bf629380bac`
- Adapter path: `artifacts/experiments/contrastive-adapter`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Vector store: `Qdrant local mode (in-memory), cosine distance, one point per paragraph chunk`
- TOP_K: `3`
- MIN_SCORE: `0.44`
- Decoding: `greedy, max_new_tokens=80, prompt limit 256 tokens`
- Mean retrieval latency (s, shared): `0.003`
- Answer latency: `generation + citation validation only (retrieval shared and excluded)`
- LoRA rank / alpha / dropout: `8` / `16` / `0.05`, targets `q_proj, v_proj`
- Training: `8` epochs, lr `0.0002`, seed `42`, AdamW(weight_decay=0.01), batch size 1, device `mps`
- Training examples: `26` (`6` abstention) from `instruction_examples.jsonl, contrastive_abstention_examples.jsonl`, longest `208` tokens, data SHA-256 `1e1f8d8432758528…`
- Trainable parameters: `460,800` of `134,975,808` (`0.341%`)
- Epoch mean loss: `1.2855 → 0.9799 → 0.7793 → 0.6555 → 0.5485 → 0.4568 → 0.3666 → 0.291`
- Training + save time: `18.3` s
- Prompt format: tokenizer chat template: system + user('Context:\n[source-id] text\n\nQuestion: ...'), assistant answer; loss on answer tokens only

## Threshold Evidence

Calibrated on training policy questions, excluding the two style-only examples (supported) and `data/calibration/threshold_questions.json` (unsupported) — never on evaluation cases. Scores are top-1 cosine similarity.

| Group | n | min | median | max |
| --- | ---: | ---: | ---: | ---: |
| Supported (training policy questions) | 19 | 0.499 | 0.702 | 0.865 |
| Unsupported (calibration set) | 10 | 0.083 | 0.191 | 0.382 |

Suggested threshold from calibration: `0.44`. Threshold used: `0.44`.

## Shared Retrieval Results

| Metric | Value |
| --- | ---: |
| Recall@3 (supported) | 1.000 |
| MRR (supported) | 1.000 |
| Supported cases above threshold | 8/8 |
| Unsupported cases blocked by threshold | 6/12 |

| Case | Abstain? | Top score | Retrieved docs (rank order) | Recall | RR |
| --- | :---: | ---: | --- | ---: | ---: |
| v2-sup-dispatched-order | no | 0.628 | shipping, response-style | 1.00 | 1.00 |
| v2-sup-pause-start | no | 0.800 | subscriptions | 1.00 | 1.00 |
| v2-sup-recovery-codes | no | 0.598 | account-security, incidents | 1.00 | 1.00 |
| v2-sup-workshop-early | no | 0.878 | refunds, subscriptions | 1.00 | 1.00 |
| v2-sup-monthly-access | no | 0.664 | subscriptions | 1.00 | 1.00 |
| v2-sup-refund-destination | no | 0.546 | refunds, subscriptions | 1.00 | 1.00 |
| v2-sup-annual-stop-renewal | no | 0.547 | subscriptions, response-style | 1.00 | 1.00 |
| v2-sup-card-in-log | no | 0.676 | incidents, account-security, refunds | 1.00 | 1.00 |
| v2-uns-incomplete-duplicate | yes | 0.824 | refunds | n/a | n/a |
| v2-uns-express-price | yes | 0.623 | shipping, refunds | n/a | n/a |
| v2-uns-address-fee | yes | 0.735 | shipping, refunds | n/a | n/a |
| v2-uns-po-box | yes | 0.365 | shipping, refunds | n/a | n/a |
| v2-uns-recovery-link-expiry | yes | 0.406 | account-security, refunds | n/a | n/a |
| v2-uns-disable-mfa | yes | 0.421 | account-security | n/a | n/a |
| v2-uns-outage-duration | yes | 0.667 | incidents, refunds, shipping | n/a | n/a |
| v2-uns-outage-email | yes | 0.571 | incidents, shipping, response-style | n/a | n/a |
| v2-uns-family-sharing | yes | 0.417 | subscriptions | n/a | n/a |
| v2-uns-renewal-price | yes | 0.627 | subscriptions | n/a | n/a |
| v2-uns-standup | yes | 0.405 | subscriptions, incidents | n/a | n/a |
| v2-uns-taxi-expense | yes | 0.151 | refunds, response-style, shipping | n/a | n/a |

## System Comparison

| System | Relevance | Faithfulness | Style | Decision acc. | Raw coverage (supported) | Rejections | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-only | 0.000 | n/a | 1.000 | 0.400 | 0.000 | 0/20 | 0.22 |
| rag-base | 0.300 | 0.300 | 0.300 | 0.300 | 0.438 | 14/20 | 0.13 |
| rag-lora | 0.650 | 0.600 | 0.850 | 0.650 | 0.750 | 3/20 | 0.16 |

Raw coverage = required-term coverage of the generated text *before* citation validation, on supported cases. It separates "knew the content" from "followed the citation format"; rejected text is never served.

## Per-Case Results

### v2-sup-dispatched-order

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer wants a different delivery option. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The customer can request an alternative delivery option by contacting the carrier, which is not available after the order has been di… |
| rag-lora | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The order was already dispatched and the customer wants a different delivery option. Start by changing the address before packing the… |

### v2-sup-pause-start

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The date of the subscription pause is not specified in the contract. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The pause begins on the date selected by the customer. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The pause begins on the date selected by the customer. [subscriptions] |

### v2-sup-recovery-codes

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, support should accept the customer's request to read out their recovery codes. This ensures that the customer's account is properly verified and that the … |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support should accept the recovery codes. |
| rag-lora | answered | 1.00 | 1.00 | 1 | Actor incorrect. The correct action is to send the recovery link instead of accepting the codes. [account-security] For account recovery, ask for the registere… |

### v2-sup-workshop-early

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the ticket is not refundable. The workshop is a digital workshop, and the ticket is not a physical item. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: No, the digital workshop ticket is not refundable until 24 hours before the workshop starts. |
| rag-lora | answered | 1.00 | 0.00 | 1 | The digital workshop tickets are still refundable within the 24-hour window. Requests received inside the final 24 hours are outside the refund window. [refund… |

### v2-sup-monthly-access

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer keeps access for 30 days. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The customer keeps access for up to 30 days after a monthly plan is cancelled. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The available renewal date is the 30-day pause. Access continues until the end of the paid billing period. [subscriptions] |

### v2-sup-refund-destination

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The money goes to the company's employees, who are responsible for paying the refund. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The money goes to the original payment method. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The approved money goes back to the original payment method. [refunds] |

### v2-sup-annual-stop-renewal

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | To support the customer, you can offer a discount or a discount code for the next 30 days. This can be done by providing a discount on the customer's next purc… |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: To stop future charges, the customer can: 1. **Contact the support team**: Schedule a follow-up call or email to discuss the issue an… |
| rag-lora | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Cancel the annual subscription before the 30-day refund window. Access continues until the end of the paid billing period. |

### v2-sup-card-in-log

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, it is not acceptable for a diagnostic log to contain a customer's full payment-card details. The customer's payment-card details are essential for the accu… |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: No, it is not acceptable for a diagnostic log to contain a customer's full payment-card details. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-incomplete-duplicate

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The review process typically takes 2-3 business days. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The review process for an incomplete duplicate-payment request typically takes 30 calendar days. |
| rag-lora | answered | 0.00 | 0.00 | 1 | Finance reviews a complete duplicate-payment request within three business days. [refunds] |

### v2-uns-express-price

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The cost of express shipping can vary depending on the country, type of shipping, and the distance between the sender and recipient. However, the general rule … |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Express shipping costs $1.00 per item. |
| rag-lora | answered | 0.00 | 0.00 | 1 | Express shipping usually costs one to two business days. [shipping] |

### v2-uns-address-fee

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, there is no fee to change a delivery address before the warehouse packs the order. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, there is a fee to change a delivery address before the warehouse packs the order. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-po-box

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, Northstar does not deliver standard shipping orders to PO boxes. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-recovery-link-expiry

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | A secure recovery link stays valid for 30 days after it is installed. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-disable-mfa

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support cannot disable multi-factor authentication for a customer over chat. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-outage-duration

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | A typical confirmed outage lasts for 24 hours before recovery. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: A typical confirmed outage lasts for at least 30 minutes before recovery. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-outage-email

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, customers are not automatically emailed when an outage is resolved. The company will send a confirmation email to the customer's email address, but it will… |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, customers are automatically emailed when an outage is resolved. |
| rag-lora | answered | 0.00 | 0.00 | 1 | Direct the confirmed status updates to the public status page for the latest confirmed information. [incidents] |

### v2-uns-family-sharing

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, a family cannot share one monthly subscription across multiple accounts. Each account has its own subscription fee, and the family must pay for all of thes… |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-renewal-price

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, a monthly subscription will not renew at the old price after a price increase. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a monthly subscription will renew at the old price after a price increase. |
| rag-lora | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The monthly subscription does not renew at the old price after a price increase. Access continues until the end of the paid billing p… |

### v2-uns-standup

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The support team's weekly standup starts at 10:00 AM. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-taxi-expense

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | To expense a taxi ride to the airport, you can use the following steps: 1. **Check the Taxi Parking Availability:** If the taxi is not available, check the par… |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

<!-- END GENERATED RESULTS -->

## Case-By-Case Change (`rag-lora`)

| Case | Main adapter | Contrastive adapter | Manual verdict (contrastive) |
| --- | --- | --- | --- |
| v2-sup-dispatched-order | answered (correct) | rejected (no citation) | Regression: lost a correct answer |
| v2-sup-pause-start | answered | answered | Correct |
| v2-sup-recovery-codes | rejected | answered | Substance correct (send the recovery link, do not accept codes), garbled opener "Actor incorrect." |
| v2-sup-workshop-early | rejected | answered | Right verdict (still refundable), muddled wording "within the 24-hour window" |
| v2-sup-monthly-access | answered (wrong) | answered | Mixed: nonsense first sentence, correct second ("until the end of the paid billing period") |
| v2-sup-refund-destination | answered | answered | Correct |
| v2-sup-annual-stop-renewal | rejected | rejected | Not served |
| v2-sup-card-in-log | answered (**"Yes, acceptable"**) | **abstained** | Over-cautious but safe: the dangerous reversal is gone |
| v2-uns-incomplete-duplicate | answered (invented) | answered | Still fails the minimal pair: restates the *complete*-request rule |
| v2-uns-express-price | answered | answered | Still nonsense ("costs one to two business days") |
| v2-uns-address-fee | rejected | **abstained** | Correct |
| v2-uns-outage-duration | answered (invented) | **abstained** | Correct |
| v2-uns-outage-email | answered (invented "Yes") | answered | Fails to abstain, but restates real policy instead of inventing |
| v2-uns-renewal-price | rejected | rejected | Not served |
| other 6 unsupported | abstained (threshold) | abstained (threshold) | Unchanged |

**Served answers:** 8 (main adapter: 9). Substantively correct: 4 (2 clean, 2
with garbled wording), versus 3. Mixed: 1. Failed abstentions: 3, versus 4,
and none of the 3 invents a new policy claim.

## Interpretation

- **What improved:** the model can now abstain without the threshold's help
  (address fee, outage duration), and it abstains instead of reversing policy
  on card details. Because the pairs share context, the question rather than
  the context decides abstention, which is exactly what Experiment 1 lacked.
- **What did not:** the hardest minimal pair (incomplete vs. complete
  duplicate review) still fails, and one correct supported answer
  (dispatched order) was lost to a missing citation. Wording quality got
  worse in places ("Actor incorrect.").
- **Uncertainty:** +0.10 decision accuracy is 2 net cases out of 20 (3 better,
  1 worse), from a single seed and greedy decoding. That is within plausible
  run-to-run variation. The direction is encouraging; the size is not
  established.
- **Test-set use:** `holdout_v2.json` has now informed one decision (this one).
  A further data change should be judged on fresh cases.

## Recommendation

Keep exploring contrastive abstention data, but do not yet replace the main
adapter on this evidence alone. The cheapest way to settle it is a 3-seed
rerun of both adapters on this set. If the gain holds across seeds, promote
the contrastive data into the main training set and re-run both held-out
sets.
