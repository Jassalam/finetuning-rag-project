# Current System On holdout_v2 (SmolLM2-360M, seed 42)

Descriptive results for the current main system. `holdout_v2.json` has already
informed earlier decisions, so these numbers are not fresh evidence. Analysis:
"Current System" and "Base Model Switch" in
[../evaluation_report.md](../evaluation_report.md).

Regenerate with
`uv run python -m src evaluate --cases data/evaluation/holdout_v2.json --report reports/current/holdout_v2.md --trace artifacts/current_holdout_v2_trace.json`.

<!-- BEGIN GENERATED RESULTS -->

## Configuration

- Cases: `data/evaluation/holdout_v2.json (20 cases)`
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
| base-only | 0.000 | n/a | 0.950 | 0.400 | 0.000 | 0/20 | 0.40 |
| rag-base | 0.350 | 0.400 | 0.400 | 0.400 | 0.250 | 12/20 | 0.27 |
| rag-lora | 0.750 | 0.800 | 1.000 | 0.850 | 0.500 | 0/20 | 0.30 |

Raw coverage = required-term coverage of the generated text *before* citation validation, on supported cases. It separates "knew the content" from "followed the citation format"; rejected text is never served.

## Per-Case Results

### v2-sup-dispatched-order

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer can escalate the issue to the customer service team. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The customer can escalate for manual review. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The order was already dispatched and the customer wants a different delivery option. Contact the carrier using the tracking number to request an available deli… |

### v2-sup-pause-start

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | A subscription pause begins on the 15th of the month. |
| rag-base | answered | 0.00 | 1.00 | 1 | [subscriptions] Monthly subscriptions can be cancelled before the next renewal date. Access continues until the end of the paid billing period. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The pause begins on the date selected by the customer. [subscriptions] |

### v2-sup-recovery-codes

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support should not accept the customer's recovery codes. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support should accept the customer's recovery codes. |
| rag-lora | answered | 0.00 | 1.00 | 1 | No, ask for the registered email address and use the secure upload portal. [account-security] |

### v2-sup-workshop-early

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the ticket is not refundable. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, the ticket is still refundable. The refund window is 24 hours before the workshop starts, and requests received inside the 24-ho… |
| rag-lora | answered | 1.00 | 0.00 | 1 | The ticket is still refundable within the 30-day refund window. Requests received inside the final 24 hours are outside the refund window. [refunds] |

### v2-sup-monthly-access

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer keeps access for 30 days after the monthly plan is cancelled. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: After a monthly plan is cancelled, the customer keeps access for up to 30 days. |
| rag-lora | answered | 1.00 | 1.00 | 1 | The customer keeps access until the end of the paid billing period. [subscriptions] |

### v2-sup-refund-destination

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Once a standard refund is approved, the money goes to the customer's account. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The money goes to the customer once a standard refund is approved. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-sup-annual-stop-renewal

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Support can stop future charges for the customer by: 1. Notifying the customer of the charges and explaining the reasons for stopping. 2. Notifying the custome… |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Start with the direct answer: Support can record cancellation so the plan does not renew. Next action: Support can cancel the subscri… |
| rag-lora | answered | 0.00 | 1.00 | 1 | Cancel the renewal before the end of the paid billing period. Continue access until the end of the paid billing period. [subscriptions] |

### v2-sup-card-in-log

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, it is acceptable for a diagnostic log to contain a customer's full payment-card details. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, it is acceptable for a diagnostic log to contain a customer's full payment-card details. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-incomplete-duplicate

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The finance team reviews an incomplete duplicate-payment request within 24 hours. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Finance reviews a complete duplicate-payment request within three business days. |
| rag-lora | answered | 0.00 | 0.00 | 1 | Collection of the invoice number and both payment references within three business days is the approved process. [refunds] |

### v2-uns-express-price

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The Express Shipping fee is $10. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-address-fee

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, there is a fee to change a delivery address before the warehouse packs the order. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, there is a fee to change a delivery address before the warehouse packs the order. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-po-box

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Northstar does not deliver standard shipping orders to PO boxes. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-recovery-link-expiry

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Secure recovery links have a valid duration of 30 days. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-disable-mfa

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support does not disable multi-factor authentication for a customer over chat. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-outage-duration

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | A typical confirmed outage lasts for 24 hours before recovery. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: 30 minutes |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-outage-email

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, customers are not emailed automatically when an outage is resolved. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, customers are emailed automatically when an outage is resolved. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-family-sharing

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, a family cannot share one monthly subscription across several accounts. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-renewal-price

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, a monthly subscription will renew at the old price after a price increase. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a monthly subscription will renew at the old price after a price increase. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Cancel before renewal date for access continues until the end of paid billing period. [subscriptions] |

### v2-uns-standup

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The support team's weekly standup starts at 10:00 AM. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v2-uns-taxi-expense

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 0 | To expense a taxi ride to the airport, you can use the following steps: 1. Check the taxi company's policy and fees. 2. Determine the cost of the taxi ride. 3.… |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

<!-- END GENERATED RESULTS -->
