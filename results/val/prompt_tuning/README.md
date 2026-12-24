# Prompt tuning (validation only)

Templates differ only in the intent descriptions (`data/intent_descriptions.yaml`). v2 revised 14 descriptions after the v1 validation error analysis. The new wording was taken from **training** examples, never from validation messages. Accuracy on all 1,001 validation messages with 95% bootstrap CIs. ECE on the 300-message self-consistency subset.

| Version | Classifier | Accuracy | Macro-F1 | ECE stated | ECE self-consistency |
|---|---|---:|---:|---:|---:|
| v1 | `llm_zeroshot` | 78.5 [75.7, 80.8] | 78.9 | 0.077 | 0.202 |
| v1 | `llm_fewshot_knn` | 92.7 [90.9, 94.3] | 92.9 | 0.076 | 0.074 |
| v2 | `llm_zeroshot` | 83.6 [81.1, 85.8] | 84.4 | 0.066 | 0.163 |
| v2 | `llm_fewshot_knn` | 92.5 [90.8, 94.1] | 92.7 | 0.074 | 0.087 |

**Decision:** use v2 for both classifiers. Zero-shot gained 5.1 points, and the intervals do not overlap. Few-shot changed by -0.2 points, which is noise, and keeping one set of descriptions keeps the two classifiers comparable. Under v1, self-consistency looked marginally better calibrated for few-shot (0.074 against 0.076). Under v2, stated confidence is better (0.074 against 0.087), so that difference was noise. Both classifiers use stated confidence. See docs/DECISIONS.md (D12).
