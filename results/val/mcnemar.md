# McNemar tests (val, full val set, all models (1001 messages))

Pairwise McNemar tests on the same examples. `A only` = A right and B wrong. Exact binomial test when discordant pairs < 25, otherwise chi-squared with continuity correction. p-values are Holm–Bonferroni corrected across all pairs.

| A | B | A only | B only | p (raw) | p (Holm) | Significant at 0.05 |
|---|---|---:|---:|---:|---:|---|
| `tfidf_lr` | `embed_lr` | 21 | 49 | 0.00125 | 0.00375 | yes |
| `tfidf_lr` | `llm_zeroshot` | 114 | 49 | 5.36e-07 | 2.14e-06 | yes |
| `tfidf_lr` | `llm_fewshot_knn` | 32 | 56 | 0.0142 | 0.0284 | yes |
| `embed_lr` | `llm_zeroshot` | 115 | 22 | 3.84e-15 | 1.92e-14 | yes |
| `embed_lr` | `llm_fewshot_knn` | 30 | 26 | 0.688 | 0.688 | no |
| `llm_zeroshot` | `llm_fewshot_knn` | 8 | 97 | 8.86e-18 | 5.31e-17 | yes |
