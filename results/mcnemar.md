# McNemar tests (test, matched LLM sample (770 messages))

Pairwise McNemar tests on the same examples. `A only` = A right and B wrong. Exact binomial test when discordant pairs < 25, otherwise chi-squared with continuity correction. p-values are Holm–Bonferroni corrected across all pairs.

| A | B | A only | B only | p (raw) | p (Holm) | Significant at 0.05 |
|---|---|---:|---:|---:|---:|---|
| `tfidf_lr` | `embed_lr` | 22 | 32 | 0.221 | 0.221 | no |
| `tfidf_lr` | `llm_zeroshot` | 71 | 33 | 0.000285 | 0.00114 | yes |
| `tfidf_lr` | `llm_fewshot_knn` | 16 | 40 | 0.00212 | 0.00635 | yes |
| `embed_lr` | `llm_zeroshot` | 69 | 21 | 7.26e-07 | 3.63e-06 | yes |
| `embed_lr` | `llm_fewshot_knn` | 14 | 28 | 0.0449 | 0.0897 | no |
| `llm_zeroshot` | `llm_fewshot_knn` | 4 | 66 | 3.08e-13 | 1.85e-12 | yes |
