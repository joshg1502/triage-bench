# Benchmark (val)

Accuracy and macro-F1 in %, with 95% bootstrap confidence intervals (1,000 resamples). ECE uses 15 equal-width bins. Cost is the **API-equivalent** cost per 1,000 messages in USD.

## full val set

| Model | n | Accuracy | Macro-F1 | ECE | Errors | p95 latency (ms) | Latency source | Cost / 1k (USD) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `tfidf_lr` | 1001 | 90.1 [88.4, 91.9] | 90.3 [87.9, 91.9] | 0.098 | 0 | 0.5 | local CPU, 200 msgs timed | 0.00 |
| `embed_lr` | 1001 | 92.9 [91.3, 94.4] | 93.3 [91.3, 94.7] | 0.059 | 0 | 11.8 | local CPU, 200 msgs timed | 0.00 |
