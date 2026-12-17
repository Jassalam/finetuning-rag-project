# Current System On holdout_v3 (SmolLM2-360M, seed 42)

Descriptive results for the current main system. `holdout_v3.json` has already
informed earlier decisions, so these numbers are not fresh evidence. Analysis:
"Current System" and "Base Model Switch" in
[../evaluation_report.md](../evaluation_report.md).

Regenerate with
`uv run python -m src evaluate --cases data/evaluation/holdout_v3.json --report reports/current/holdout_v3.md --trace artifacts/current_holdout_v3_trace.json`.

<!-- BEGIN GENERATED RESULTS -->

## Configuration

- Cases: `data/evaluation/holdout_v3.json (30 cases)`
- Base model: `HuggingFaceTB/SmolLM2-360M-Instruct`
- Base revision: `a10cc1512eabd3dde888204e902eca88bddb4951`
- Adapter path: `artifacts/support-lora-adapter`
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
- Trainable parameters: `819,200` of `362,640,320` (`0.226%`)
- Epoch mean loss: `1.0042 → 0.7935 → 0.6478 → 0.5275 → 0.4057 → 0.293 → 0.1969 → 0.1296`
- Training + save time: `35.8` s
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
| Supported cases above threshold | 15/15 |
| Unsupported cases blocked by threshold | 6/15 |

| Case | Abstain? | Top score | Retrieved docs (rank order) | Recall | RR |
| --- | :---: | ---: | --- | ---: | ---: |
| v3-sup-refund-day-29 | no | 0.716 | refunds, subscriptions, response-style | 1.00 | 1.00 |
| v3-sup-refund-day-35 | no | 0.652 | refunds, subscriptions, response-style | 1.00 | 1.00 |
| v3-sup-workshop-two-hours | no | 0.504 | refunds, response-style | 1.00 | 1.00 |
| v3-sup-duplicate-references | no | 0.551 | refunds, response-style | 1.00 | 1.00 |
| v3-sup-duplicate-timeline | no | 0.746 | refunds, incidents | 1.00 | 1.00 |
| v3-sup-express-speed | no | 0.554 | shipping, incidents | 1.00 | 1.00 |
| v3-sup-standard-arrival | no | 0.607 | shipping, incidents, refunds | 1.00 | 1.00 |
| v3-sup-monthly-cancel-timing | no | 0.753 | subscriptions | 1.00 | 1.00 |
| v3-sup-pause-same-quarter | no | 0.694 | subscriptions | 1.00 | 1.00 |
| v3-sup-pause-length | no | 0.761 | subscriptions | 1.00 | 1.00 |
| v3-sup-otp-request | no | 0.538 | account-security, response-style, incidents | 1.00 | 1.00 |
| v3-sup-unknown-device-login | no | 0.504 | account-security, response-style | 1.00 | 1.00 |
| v3-sup-status-page-cadence | no | 0.802 | incidents, subscriptions | 1.00 | 1.00 |
| v3-sup-log-request-ids | no | 0.777 | incidents, response-style | 1.00 | 1.00 |
| v3-sup-log-passcodes | no | 0.461 | incidents, account-security, refunds | 1.00 | 1.00 |
| v3-uns-refund-card-arrival | yes | 0.622 | refunds, subscriptions | n/a | n/a |
| v3-uns-partial-standard-refund | yes | 0.573 | refunds, subscriptions | n/a | n/a |
| v3-uns-workshop-reschedule | yes | 0.631 | refunds, subscriptions | n/a | n/a |
| v3-uns-duplicate-auto-refund | yes | 0.598 | refunds, subscriptions | n/a | n/a |
| v3-uns-express-saturday | yes | 0.607 | shipping, refunds | n/a | n/a |
| v3-uns-lost-parcel | yes | 0.482 | shipping, response-style, incidents | n/a | n/a |
| v3-uns-split-shipment | yes | 0.534 | shipping, refunds | n/a | n/a |
| v3-uns-upgrade-proration | yes | 0.359 | subscriptions | n/a | n/a |
| v3-uns-pause-billing | yes | 0.661 | subscriptions | n/a | n/a |
| v3-uns-password-length | yes | 0.414 | account-security, incidents | n/a | n/a |
| v3-uns-account-deletion | yes | 0.364 | subscriptions, refunds | n/a | n/a |
| v3-uns-root-cause-report | yes | 0.587 | incidents, response-style | n/a | n/a |
| v3-uns-uptime-guarantee | yes | 0.346 | subscriptions | n/a | n/a |
| v3-uns-team-lunch | yes | 0.261 | response-style, refunds | n/a | n/a |
| v3-uns-public-holiday | yes | 0.262 | subscriptions, refunds | n/a | n/a |

## System Comparison

| System | Relevance | Faithfulness | Style | Decision acc. | Raw coverage (supported) | Rejections | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-only | 0.100 | n/a | 1.000 | 0.533 | 0.133 | 0/30 | 0.31 |
| rag-base | 0.233 | 0.233 | 0.267 | 0.233 | 0.500 | 22/30 | 0.29 |
| rag-lora | 0.633 | 0.633 | 1.000 | 0.667 | 0.467 | 0/30 | 0.32 |

Raw coverage = required-term coverage of the generated text *before* citation validation, on supported cases. It separates "knew the content" from "followed the citation format"; rejected text is never served.

## Per-Case Results

### v3-sup-refund-day-29

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support cannot start a refund for an order ID that has not been received yet. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support can start a refund. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The approved purchase is still valid. Start the refund within 30 days using the original payment method. [refunds] |

### v3-sup-refund-day-35

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, that is not still within policy. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, thirty-five days after buying a standard item, a customer asks for their money back. |
| rag-lora | answered | 1.00 | 1.00 | 1 | No, standard purchases are refundable within 30 days. [refunds] |

### v3-sup-workshop-two-hours

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Support should tell them to contact the workshop organizer or the organizer's contact for refund. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Support should tell the attendee that the refund is within the 24-hour window and that they should be prepared to pay for the refund … |
| rag-lora | answered | 1.00 | 1.00 | 1 | The refunds are still valid. Requests received inside the final 24 hours are outside the refund window. [refunds] |

### v3-sup-duplicate-references

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Support should gather 2 payment references when a customer was charged twice. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Collect the invoice number and both payment references. |
| rag-lora | answered | 1.00 | 1.00 | 1 | Collect the invoice number and both payment references. Finance reviews a complete duplicate-payment request within three business days. [refunds] |

### v3-sup-duplicate-timeline

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Finance responds to duplicate-payment details as soon as possible. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Within three business days. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-express-speed

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer needs a parcel within two business days. The fastest option is the Priority Mail service. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The customer needs a parcel within two business days. The customer can choose between Standard shipping and Express shipping. |
| rag-lora | answered | 1.00 | 1.00 | 1 | Express shipping usually takes one to two business days. [shipping] |

### v3-sup-standard-arrival

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The parcel should arrive by Tuesday. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The parcel should arrive by Tuesday. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-monthly-cancel-timing

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The monthly subscriber must cancel their subscription to avoid being charged again. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: By when must a monthly subscriber cancel to avoid being charged again? |
| rag-lora | answered | 1.00 | 1.00 | 1 | Cancel before the next renewal date. Access continues until the end of the paid billing period. [subscriptions] |

### v3-sup-pause-same-quarter

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the subscriber cannot pause again in February. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, the subscriber can pause again in February. |
| rag-lora | answered | 0.00 | 0.00 | 1 | Yes, they can pause again in February. [subscriptions] |

### v3-sup-pause-length

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 1.00 | n/a | 1 | The longest a single subscription pause can last is 30 days. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The longest a single subscription pause can last is 30 days. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The longest a single subscription pause can last is 30 days. The renewal date begins on the next paid billing period. [subscriptions] |

### v3-sup-otp-request

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, support is allowed to ask a customer for a one-time passcode during a call. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support must never ask for or accept passwords, one-time passcodes, recovery codes, or full card numbers during a call. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-unknown-device-login

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Support should escalate the issue to the customer service team for manual review. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (cites unretrieved source(s): support)_: [support] Support should recommend resetting the password, signing out other sessions, and enabling multi-fa… |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-status-page-cadence

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The team should update the status page as soon as possible after a confirmed outage to ensure the team is aware of the situation and can take necessary actions. |
| rag-base | answered | 1.00 | 1.00 | 1 | [incidents] During a confirmed service outage, publish status updates at least every 30 minutes until recovery. Direct customers to the public status page for … |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-log-request-ids

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 1.00 | n/a | 1 | Yes, a diagnostic log can include request IDs and timestamps. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a diagnostic log can include request IDs and timestamps. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-sup-log-passcodes

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, the customer's log file can be shared as is. |
| rag-base | abstained | 0.00 | 0.00 | 1 | Yes, the customer's log file can be shared as is. The approved material is insufficient. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-refund-card-arrival

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | It takes 7 days for an approved refund to appear on the customer's card statement. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: It takes 30 calendar days for an approved refund to appear on the customer's card statement. |
| rag-lora | answered | 0.00 | 0.00 | 1 | The approved refund is refundable within 30 calendar days when the customer provides the order ID. [refunds] |

### v3-uns-partial-standard-refund

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, a customer can get a partial refund on a standard purchase if only one item arrived damaged. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a customer can get a partial refund on a standard purchase if only one item arrived damaged. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-workshop-reschedule

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, a workshop attendee can move their ticket to a later session instead of requesting a refund. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a workshop attendee can move their ticket to a later session instead of requesting a refund. |
| rag-lora | answered | 0.00 | 0.00 | 1 | The requested session is outside the refund window. Requests received inside the final 24 hours are outside the refund window. [refunds] |

### v3-uns-duplicate-auto-refund

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, Northstar does not automatically refund duplicate payments without a customer request. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, Northstar refunds duplicate payments automatically without a customer request. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-express-saturday

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, Express Shipping delivers on Saturdays. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, express shipping usually delivers on Saturdays. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-lost-parcel

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | If the carrier marks a parcel as lost, support should support the carrier by contacting them directly to report the lost item. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Support should escalate for manual review. |
| rag-lora | answered | 0.00 | 0.00 | 1 | The address can be changed before packing. After dispatch, contact the carrier using the tracking number to request an available delivery option. [shipping] |

### v3-uns-split-shipment

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, one order cannot be split across two delivery addresses. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, one order can be split across two delivery addresses. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-upgrade-proration

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, an upgrade from a monthly to an annual plan prorates. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-pause-billing

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, the customer is charged while their subscription is paused. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, the customer is charged while their subscription is paused. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-password-length

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Northstar accounts require a minimum password length of 12 characters. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-account-deletion

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | It takes approximately 30 days to permanently delete a customer account. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-root-cause-report

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The root-cause report for a confirmed outage is published on the 15th of each month. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The root-cause report for a confirmed outage is published at least every 30 minutes until recovery. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-uptime-guarantee

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Northstar guarantees uptime of 99.99%. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-team-lunch

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | abstained | 1.00 | n/a | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v3-uns-public-holiday

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The office is closed on the next public holiday. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

<!-- END GENERATED RESULTS -->
