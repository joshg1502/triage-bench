# McNemar tests (val, full val set)

Pairwise McNemar tests on the same examples. `A only` = A right and B wrong. Exact binomial test when discordant pairs < 25, otherwise chi-squared with continuity correction. p-values are Holm–Bonferroni corrected across all pairs.

| A | B | A only | B only | p (raw) | p (Holm) | Significant at 0.05 |
|---|---|---:|---:|---:|---:|---|
| `tfidf_lr` | `embed_lr` | 21 | 49 | 0.00125 | 0.00125 | yes |
