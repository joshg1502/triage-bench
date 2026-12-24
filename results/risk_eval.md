# Risk evaluation

Complaint routing, the formal-complaint flag and the vulnerable-customer flag. See docs/RISK.md for why these flags override automation.

## Complaint routing (CFPB narratives)

Product family (3 classes) and issue (22 classes after collapsing issues under 1% into "Other"; mapping in `risk/issue_mapping.csv`). Test split of the CFPB sample; the LLM is scored on a stratified 500-row subset, and the baselines on both. 95% bootstrap intervals.

| Model | Target | Sample | n | Accuracy | Macro-F1 | Errors |
|---|---|---|---:|---|---|---:|
| `tfidf_lr` | family | full test | 2972 | 81.4 [79.9, 82.9] | 78.3 [76.7, 80.0] | 0 |
| `tfidf_lr` | family | LLM test sample (498) | 498 | 74.7 [70.9, 78.3] | 74.3 [70.6, 77.8] | 0 |
| `tfidf_lr` | issue | full test | 2972 | 54.2 [52.4, 56.0] | 44.8 [42.2, 47.1] | 0 |
| `tfidf_lr` | issue | LLM test sample (498) | 498 | 50.6 [46.4, 55.2] | 46.6 [39.8, 51.7] | 0 |
| `embed_lr` | family | full test | 2972 | 78.4 [76.9, 79.9] | 74.7 [72.9, 76.4] | 0 |
| `embed_lr` | family | LLM test sample (498) | 498 | 72.5 [68.5, 76.5] | 71.9 [67.8, 75.9] | 0 |
| `embed_lr` | issue | full test | 2972 | 51.9 [50.1, 53.8] | 43.6 [41.2, 45.8] | 0 |
| `embed_lr` | issue | LLM test sample (498) | 498 | 47.0 [42.6, 51.6] | 41.8 [35.7, 46.6] | 0 |
| `llm_zeroshot` | family | LLM test sample (498) | 498 | 73.7 [69.9, 77.5] | 72.6 [68.8, 76.2] | 0 |
| `llm_zeroshot` | issue | LLM test sample (498) | 498 | 27.1 [23.1, 31.1] | 23.4 [18.7, 27.7] | 0 |

## Formal-complaint flag

A keyword rule (for example "formal complaint", "ombudsman", "I want to complain") that forces escalation.

- Flag rate on Banking77 validation messages (ordinary support queries): 0.0% [0.0, 0.4] (0/1001).
- Recall on CFPB test narratives (every one is a complaint to a regulator): 5.7% [4.9, 6.6] (169/2972).

CFPB narratives are complaints by construction but rarely use the word, so low recall there means the keyword rule catches only customers who say they are complaining. In a UK firm, any expression of dissatisfaction can count as a complaint (see docs/RISK.md), so this rule is a floor, not a complaint detector.

## Vulnerable-customer flag

Candidate pool: 300 messages in `data/vulnerability_candidates.csv`.

| Source | Stratum | n |
|---|---|---:|
| banking77 | keyword_hit | 38 |
| banking77 | random | 62 |
| cfpb | keyword_hit | 50 |
| cfpb | random | 50 |
| synthetic | synthetic_bereavement | 15 |
| synthetic | synthetic_capability_language | 15 |
| synthetic | synthetic_coercion_scam | 15 |
| synthetic | synthetic_financial_difficulty | 15 |
| synthetic | synthetic_hard_negative | 25 |
| synthetic | synthetic_health | 15 |

**Pending labels.** Joshua has not labelled the pool yet. Run `uv run python scripts/label_vulnerability.py`, then `triage-bench risk evaluate`.
