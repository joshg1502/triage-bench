# Benchmark (test)

Accuracy and macro-F1 in %, with 95% bootstrap confidence intervals (1,000 resamples). ECE uses 15 equal-width bins. Cost is the **API-equivalent** cost per 1,000 messages in USD.

## matched LLM sample (770 messages)

| Model | n | Accuracy | Macro-F1 | ECE | Errors | p95 latency (ms) | Latency source | Cost / 1k (USD) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `tfidf_lr` | 770 | 92.1 [90.1, 93.9] | 92.1 [89.6, 93.7] | 0.106 | 0 | 0.5 | local CPU, 200 msgs timed | 0.00 |
| `embed_lr` | 770 | 93.4 [91.7, 95.2] | 93.2 [91.1, 94.7] | 0.054 | 0 | 14.0 | local CPU, 200 msgs timed | 0.00 |
| `llm_zeroshot` | 770 | 87.1 [84.7, 89.5] | 86.7 [83.7, 88.6] | 0.110 | 0 | 3123.7 | claude_code CLI wall-clock (incl. process start-up; not comparable) | 0.32 |
| `llm_fewshot_knn` | 770 | 95.2 [93.6, 96.6] | 95.1 [93.3, 96.4] | 0.071 | 0 | 2754.6 | claude_code CLI wall-clock (incl. process start-up; not comparable) | 0.36 |

## full test set

| Model | n | Accuracy | Macro-F1 | ECE | Errors | p95 latency (ms) | Latency source | Cost / 1k (USD) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `tfidf_lr` | 3080 | 91.3 [90.4, 92.4] | 91.3 [90.3, 92.3] | 0.100 | 0 | 0.5 | local CPU, 200 msgs timed | 0.00 |
| `embed_lr` | 3080 | 93.2 [92.4, 94.2] | 93.2 [92.3, 94.1] | 0.055 | 0 | 14.0 | local CPU, 200 msgs timed | 0.00 |
