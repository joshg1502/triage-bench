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

Recall is the headline metric. The chosen flag is the LLM's own yes/no answer: on the natural (non-synthetic) labelled messages (41 positives) it had the highest recall and the highest precision of the options below. It was chosen after seeing these labels, so its row is optimistic; a fresh labelled sample is needed to confirm it. For comparison, the threshold rule flags a message if the keyword pre-filter fires or the LLM probability is at least 0.97, the highest threshold that reaches recall 0.95 on the same messages; it is not used. The natural set is enriched with keyword hits, so its precision is not the precision on live traffic.

**Natural messages**

| Detector | Recall | Precision | Flag rate |
|---|---|---|---|
| Keyword pre-filter | 92.7% [80.6, 97.5] (38/41) | 40.0% [30.7, 50.1] (38/95) | 47.5% [40.7, 54.4] (95/200) |
| **LLM yes/no (chosen)** | 100.0% [91.4, 100.0] (41/41) | 50.6% [40.0, 61.2] (41/81) | 40.5% [33.9, 47.4] (81/200) |
| Keyword or LLM | 100.0% [91.4, 100.0] (41/41) | 35.3% [27.2, 44.4] (41/116) | 58.0% [51.1, 64.6] (116/200) |
| Threshold rule (keyword or p >= 0.97), not used | 95.1% [83.9, 98.7] (39/41) | 40.6% [31.3, 50.6] (39/96) | 48.0% [41.2, 54.9] (96/200) |

**Synthetic messages**

| Detector | Recall | Precision | Flag rate |
|---|---|---|---|
| Keyword pre-filter | 51.4% [40.1, 62.6] (37/72) | 92.5% [80.1, 97.4] (37/40) | 40.0% [30.9, 49.8] (40/100) |
| **LLM yes/no (chosen)** | 100.0% [94.9, 100.0] (72/72) | 96.0% [88.9, 98.6] (72/75) | 75.0% [65.7, 82.5] (75/100) |
| Keyword or LLM | 100.0% [94.9, 100.0] (72/72) | 93.5% [85.7, 97.2] (72/77) | 77.0% [67.8, 84.2] (77/100) |
| Threshold rule (keyword or p >= 0.97), not used | 58.3% [46.8, 69.0] (42/72) | 93.3% [82.1, 97.7] (42/45) | 45.0% [35.6, 54.8] (45/100) |
