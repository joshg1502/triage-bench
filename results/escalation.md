# Escalation policy

Target: at least **97% accuracy on automated messages**. For each policy the confidence threshold that automates the most messages while meeting the target was chosen on the validation set. A message is *misrouted* when it is automated with the wrong intent. `ensemble_agree` uses the few-shot LLM's label only when `embed_lr` agrees with it, and escalates otherwise.

**Recommended policy: `embed_lr` with threshold 0.529**: the cheapest policy whose validation coverage at the target is within 1 point(s) of the best (92.6%, `ensemble_agree`). This rule was fixed before the test run.

On the test set (matched LLM test sample (770 messages)), out of 10,000 messages it would:

- automate **9,325** (93.2%), with 96.8% of those routed correctly;
- misroute **299**;
- send **675** to agents.

With the always-human rule applied as well, it would automate 8,312, misroute 273 and send 1,688 to agents.

Accuracy on automated messages fell below the 97% target on test. A threshold chosen to just meet a target on validation is optimistic, because it is fitted to that sample.

## Test (matched LLM test sample (770 messages)), threshold only

| Policy | n | Threshold | Coverage | Accuracy on automated | Automated / 10k | Misrouted / 10k | To agents / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tfidf_lr` | 770 | 0.638 | 79.7% | 98.0% | 7,974 | 156 | 2,026 |
| `embed_lr` | 770 | 0.529 | 93.2% | 96.8% | 9,325 | 299 | 675 |
| `llm_zeroshot` | 770 | 0.850 | 47.5% | 98.1% | 4,753 | 91 | 5,247 |
| `llm_fewshot_knn` | 770 | 0.750 | 90.0% | 98.7% | 9,000 | 117 | 1,000 |
| `ensemble_agree` | 770 | 0.350 | 94.0% | 97.4% | 9,403 | 247 | 597 |

## Test (matched LLM test sample (770 messages)), threshold plus always-human rule

| Policy | n | Threshold | Coverage | Accuracy on automated | Automated / 10k | Misrouted / 10k | To agents / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tfidf_lr` | 770 | 0.638 | 71.0% | 98.0% | 7,104 | 143 | 2,896 |
| `embed_lr` | 770 | 0.529 | 83.1% | 96.7% | 8,312 | 273 | 1,688 |
| `llm_zeroshot` | 770 | 0.850 | 43.2% | 98.2% | 4,325 | 78 | 5,675 |
| `llm_fewshot_knn` | 770 | 0.750 | 80.5% | 98.7% | 8,052 | 104 | 1,948 |
| `ensemble_agree` | 770 | 0.350 | 83.9% | 97.4% | 8,390 | 221 | 1,610 |

## Validation (thresholds chosen here), threshold only

| Policy | n | Threshold | Coverage | Accuracy on automated | Automated / 10k | Misrouted / 10k | To agents / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tfidf_lr` | 1001 | 0.638 | 77.9% | 97.1% | 7,792 | 230 | 2,208 |
| `embed_lr` | 1001 | 0.529 | 92.2% | 97.1% | 9,221 | 270 | 779 |
| `llm_zeroshot` | 1001 | 0.850 | 43.5% | 97.2% | 4,346 | 120 | 5,654 |
| `llm_fewshot_knn` | 1001 | 0.750 | 86.5% | 97.8% | 8,651 | 190 | 1,349 |
| `ensemble_agree` | 1001 | 0.350 | 92.6% | 97.1% | 9,261 | 270 | 739 |

## Validation, threshold plus always-human rule

| Policy | n | Threshold | Coverage | Accuracy on automated | Automated / 10k | Misrouted / 10k | To agents / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tfidf_lr` | 1001 | 0.638 | 68.9% | 97.0% | 6,893 | 210 | 3,107 |
| `embed_lr` | 1001 | 0.529 | 81.8% | 97.1% | 8,182 | 240 | 1,818 |
| `llm_zeroshot` | 1001 | 0.850 | 38.3% | 97.4% | 3,826 | 100 | 6,174 |
| `llm_fewshot_knn` | 1001 | 0.750 | 76.4% | 97.9% | 7,642 | 160 | 2,358 |
| `ensemble_agree` | 1001 | 0.350 | 81.8% | 96.9% | 8,182 | 250 | 1,818 |

## Hard rules

These always escalate, whatever the confidence: a possible vulnerable-customer signal, a formal complaint, or a predicted intent in `config/always_human_intents.yaml`: `compromised_card`, `lost_or_stolen_card`, `lost_or_stolen_phone`, `card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `direct_debit_payment_not_recognised`, `transaction_charged_twice`, `request_refund`. Banking77 has no vulnerability or complaint labels, so the tables above apply only the always-human intent rule; the other two rules are evaluated in `risk_eval.md`.
