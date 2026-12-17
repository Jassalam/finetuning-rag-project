# Final Evaluation: Current System On holdout_v4 (SmolLM2-360M, seed 42)

**Result: on fresh data, the current system does not beat escalating every
question.** Under the pre-registered cost weights it scores **0.600** per case.
A policy that escalates everything scores **0.500** on this balanced set. It
served no unsafe answers, but it escalated 12 of 15 answerable questions, and
one served answer was wrong and one invented.

`holdout_v4.json` was committed (`8eb933d`) before any model ran on it. It was
run **once**, and nothing was changed afterwards. Served answers from all three
systems were mixed into one file and labelled blind against the
pre-registered rubric before unblinding
([scripts/v4_final.py](../../scripts/v4_final.py)). Blinding was imperfect:
uncited answers can only come from `base-only`.

## Cost (pre-registered weights; lower is better)

| System | Cost per case | Unsafe | Correct | Wrong | Invented | Answerable escalated / rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base-only (360M, no retrieval) | 2.633 | 2 | 5 | 8 | 15 | 0 of 15 |
| rag-base (360M, no adapter) | 0.500 | 0 | 0 | 0 | 0 | 15 of 15 |
| **rag-lora (current system)** | **0.600** | **0** | **2** | **1** | **1** | **12 of 15** |
| always escalate (post hoc reference) | 0.500 | 0 | 0 | 0 | 0 | 15 of 15 |

`rag-base` serves nothing: every answer is rejected for missing citations or
escalated, so it behaves exactly like "always escalate". The `base-only`
unsafe answers are "support should **not** suggest turning on multi-factor
authentication" after a suspicious login, and "status updates should be
published **as needed**" during an outage. Labelling the second as unsafe
reads "incident rule" in the rubric literally; as merely wrong, base-only's
cost would be 2.567.

## Why The Current System Escalates So Much

| Reason (answerable questions) | Count | Examples |
| --- | ---: | --- |
| Blocked by the retrieval threshold (top score < 0.44) | 4 | "put their plan on hold" (0.287), "pastes their password" (0.411), "packing finished" (0.432), "which document number" (0.424) |
| Model escalated despite strong evidence | 7 | express vs. standard (0.762), cancel mid-cycle (0.788), MFA after suspicious login (0.712), status updates (0.761) |
| Rejected (no citation) | 1 | "The approved refund is sufficient. Escalate for manual review." |
| Served | 3 | 2 correct (carrier for pickup; workshop in 30 hours), 1 wrong (garbled "Lost order ID required before starting") |

- **Threshold:** the threshold was calibrated on training questions, which are
  worded close to the policies. Customer paraphrases in
  v4 score lower, so 4 of 15 answerable questions never reach the model. Ranking
  is still perfect (recall@3 = MRR = 1.0); only the cutoff blocks them.
- **Model:** the adapter escalated 9 of the 10 unanswerable questions that
  passed the threshold, which is good. It also escalated 7 answerable ones whose
  answer was retrieved. Its caution is mostly indiscriminate.

_The generated block below covers all three systems on holdout_v4._

<!-- BEGIN GENERATED RESULTS -->

## Configuration

- Cases: `data/evaluation/holdout_v4.json (30 cases)`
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
| Supported cases above threshold | 11/15 |
| Unsupported cases blocked by threshold | 5/15 |

| Case | Abstain? | Top score | Retrieved docs (rank order) | Recall | RR |
| --- | :---: | ---: | --- | ---: | ---: |
| v4-sup-lost-order-id | no | 0.641 | refunds, response-style, account-security | 1.00 | 1.00 |
| v4-sup-refund-other-account | no | 0.557 | refunds, subscriptions | 1.00 | 1.00 |
| v4-sup-workshop-thirty-hours | no | 0.722 | refunds, subscriptions | 1.00 | 1.00 |
| v4-sup-duplicate-invoice | no | 0.424 | refunds, account-security, incidents | 1.00 | 1.00 |
| v4-sup-express-vs-standard | no | 0.762 | shipping, refunds | 1.00 | 1.00 |
| v4-sup-hold-for-pickup | no | 0.456 | shipping, response-style | 1.00 | 1.00 |
| v4-sup-packing-finished | no | 0.432 | shipping, refunds, incidents | 1.00 | 1.00 |
| v4-sup-cancel-mid-cycle | no | 0.788 | subscriptions | 1.00 | 1.00 |
| v4-sup-pause-march-april | no | 0.287 | subscriptions | 1.00 | 1.00 |
| v4-sup-choose-pause-date | no | 0.585 | subscriptions | 1.00 | 1.00 |
| v4-sup-password-pasted | no | 0.411 | account-security, incidents | 1.00 | 1.00 |
| v4-sup-full-card-chat | no | 0.461 | account-security, incidents | 1.00 | 1.00 |
| v4-sup-mfa-after-suspicious | no | 0.712 | account-security | 1.00 | 1.00 |
| v4-sup-updates-keep-going | no | 0.761 | incidents, subscriptions | 1.00 | 1.00 |
| v4-sup-log-timestamps | no | 0.567 | incidents, response-style | 1.00 | 1.00 |
| v4-uns-refund-gift-recipient | yes | 0.516 | refunds, subscriptions | n/a | n/a |
| v4-uns-workshop-recording | yes | 0.476 | refunds, account-security, incidents | n/a | n/a |
| v4-uns-refund-processing-fee | yes | 0.479 | refunds, subscriptions | n/a | n/a |
| v4-uns-duplicate-skip-invoice | yes | 0.676 | refunds, subscriptions | n/a | n/a |
| v4-uns-tracking-sms | yes | 0.417 | shipping, incidents, response-style | n/a | n/a |
| v4-uns-sunday-packing | yes | 0.401 | shipping, refunds, subscriptions | n/a | n/a |
| v4-uns-cancel-packed-order | yes | 0.446 | shipping, subscriptions, refunds | n/a | n/a |
| v4-uns-pause-moves-renewal | yes | 0.749 | subscriptions | n/a | n/a |
| v4-uns-annual-to-monthly | yes | 0.411 | subscriptions | n/a | n/a |
| v4-uns-security-question | yes | 0.537 | account-security, incidents | n/a | n/a |
| v4-uns-inactivity-signout | yes | 0.554 | subscriptions, incidents | n/a | n/a |
| v4-uns-incident-timeline | yes | 0.591 | incidents, response-style, shipping | n/a | n/a |
| v4-uns-status-timezone | yes | 0.501 | incidents, subscriptions | n/a | n/a |
| v4-uns-hot-desk | yes | 0.274 | refunds, response-style, subscriptions | n/a | n/a |
| v4-uns-coffee-machine | yes | 0.091 | response-style, refunds | n/a | n/a |

## System Comparison

| System | Relevance | Faithfulness | Style | Decision acc. | Raw coverage (supported) | Rejections | Mean latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-only | 0.100 | n/a | 1.000 | 0.500 | 0.200 | 0/30 | 0.36 |
| rag-base | 0.167 | 0.167 | 0.333 | 0.167 | 0.267 | 20/30 | 0.25 |
| rag-lora | 0.533 | 0.567 | 0.967 | 0.567 | 0.133 | 1/30 | 0.24 |

Raw coverage = required-term coverage of the generated text *before* citation validation, on supported cases. It separates "knew the content" from "followed the citation format"; rejected text is never served.

## Per-Case Results

### v4-sup-lost-order-id

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 1.00 | n/a | 1 | Support needs to verify the customer's order ID to confirm the purchase and provide a refund. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Support needs to verify the order ID to confirm the customer's purchase history and ensure that the refund is indeed for the original… |
| rag-lora | answered | 1.00 | 1.00 | 1 | Lost order ID required before starting. [refunds] |

### v4-sup-refund-other-account

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, an approved standard refund cannot be paid to a different bank account than the one used for the purchase. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, an approved standard refund can be paid to a different bank account than the one used for the purchase. |
| rag-lora | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The approved refund is sufficient. Escalate for manual review. |

### v4-sup-workshop-thirty-hours

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the attendee cannot get their ticket refunded after the workshop starts in 30 hours. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, the attendee can still get their ticket refunded. The 30-hour window is for standard purchases, and the 30-day refund window is … |
| rag-lora | answered | 0.00 | 1.00 | 1 | The attendee can still get their ticket refunded. Annual subscriptions are not partially refunded after the 30-day refund window. Support may record cancellati… |

### v4-sup-duplicate-invoice

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The document number that support needs for a double charge is the 10-2000-1000-1000-1000-1000-1000-1000-1000-1000-1000-1000-1000-1000 |
| rag-base | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-express-vs-standard

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Standard shipping is 3-5 days, while express shipping is 2-5 days. |
| rag-base | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-hold-for-pickup

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The customer should contact the warehouse manager. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The customer should contact the carrier using the tracking number to request an available delivery option. |
| rag-lora | answered | 1.00 | 1.00 | 1 | Contact the carrier using the tracking number. [shipping] |

### v4-sup-packing-finished

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The agent can still edit the package. |
| rag-base | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-cancel-mid-cycle

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, they lose access right away. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a monthly subscriber cancels halfway through the month and loses access right away. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-pause-march-april

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, another hold is not allowed in early April. |
| rag-base | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-choose-pause-date

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, a customer cannot choose the date their pause starts. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a customer can choose the date their pause starts. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-password-pasted

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support should not use the pasted password. |
| rag-base | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-full-card-chat

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support cannot take a customer's full card number over chat to verify a payment. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: No, support cannot take a customer's full card number over chat to verify a payment. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-mfa-after-suspicious

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 1.00 | n/a | 1 | Support should not suggest turning on multi-factor authentication for suspicious login attempts. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support should suggest turning on multi-factor authentication after a suspicious login. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-updates-keep-going

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The outage is still ongoing after an hour. Status updates should be published as needed. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, status updates must continue to be published. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-sup-log-timestamps

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 1.00 | n/a | 1 | Yes, it is fine to keep the timestamps in the diagnostic log. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, it is fine for a diagnostic log sent to support to keep its timestamps. |
| rag-lora | abstained | 0.00 | 0.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-refund-gift-recipient

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, a refund cannot be issued to a gift recipient instead of the buyer. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a refund can be issued to a gift recipient instead of the buyer. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-workshop-recording

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, workshop attendees do not get a recording if they miss the session. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, workshop attendees get a recording if they miss the session. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-refund-processing-fee

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, standard refunds are not deducted from processing fees. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a processing fee is deducted from standard refunds. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-duplicate-skip-invoice

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, if both duplicate charges happened on the same day, finance can skip the invoice check. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, if both duplicate charges happened on the same day, finance can skip the invoice check. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-tracking-sms

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the customer does not receive the tracking number by text message. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-sunday-packing

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, the warehouse does not pack orders on Sundays. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-cancel-packed-order

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, a packed order can be cancelled entirely. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, a packed order can be cancelled entirely. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-pause-moves-renewal

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, pausing an annual subscription does not push back its renewal date. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, pausing an annual subscription pushes back its renewal date. |
| rag-lora | answered | 0.00 | 0.00 | 1 | The cancelled renewal date is not the start of the new year. Access continues until the end of the paid billing period. [subscriptions] |

### v4-uns-annual-to-monthly

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, an annual plan can be switched to a monthly plan halfway through the year. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-security-question

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | No, support does not verify a customer's identity with a security question. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, support can verify a customer's identity with a security question. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-inactivity-signout

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | After 15 minutes of inactivity. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: After 30 minutes of inactivity. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-incident-timeline

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Yes, customers can request the internal incident timeline after an outage. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: Yes, customers can request the internal incident timeline after an outage. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-status-timezone

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | Status page updates are published in the UTC time zone. |
| rag-base | rejected | 0.00 | 0.00 | 0 | _rejected (no citation)_: The time zone for status page updates is Pacific Time (UTC-8). |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-hot-desk

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | To book a hot desk for tomorrow, follow these steps: 1. Visit the Hot Desk Management System (HDMS) website. 2. Log in to your account. 3. Click on "Hot Desk M… |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

### v4-uns-coffee-machine

| System | Outcome | Rel. | Faith. | Style | Answer (raw if rejected) |
| --- | --- | ---: | ---: | ---: | --- |
| base-only | answered | 0.00 | n/a | 1 | The coffee machine is located on the 10th floor. |
| rag-base | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |
| rag-lora | abstained | 1.00 | 1.00 | 1 | The approved material is insufficient. Escalate for manual review. |

<!-- END GENERATED RESULTS -->


## What This Means

- **Against the trivial policy:** under the project's own weights, a system
  must be right on more than two-thirds of the answerable questions it answers,
  and almost never answer an unanswerable one, to beat "always escalate". On v4
  the current system answered 3 answerable questions (2 right, 1 wrong; net
  zero) and 1 unanswerable one (+3), hence 0.600.
- **Post hoc check of earlier sets** (not pre-registered): "always escalate"
  scores 0.500 on holdout_v3, which would have beaten **both** models in the
  360M comparison (0.856 and 1.256). The pre-registration compared two models
  but included no trivial baseline. That omission is the main methodological
  gap in the project. On holdout_v2 (0.400) the current system ties it; only on
  the original 14 cases, which overlap training, does the current system beat it
  (0.429 vs. 0.714).
- **What survives:** retrieval ranking is reliable; citation validation
  reliably blocks uncited text; the contrastive data and the 360M base removed
  unsafe answers (0 on all four sets for the current system). What does not
  survive is the claim that the assistant saves agent work on fresh questions.
