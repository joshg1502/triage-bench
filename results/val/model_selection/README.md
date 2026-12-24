# LLM model selection (validation pilot)

Both Claude models through the `claude_code` provider on the same 77 validation messages (1 per intent), prompt templates zs-v1 and fs-v1, effort `low`. Accuracy in % with 95% bootstrap CIs. Cost per call is the API-equivalent cost measured in the 20-call pilot.

| CLI model | Classifier | Accuracy | Macro-F1 | ECE | Pilot cost / call (USD) |
|---|---|---:|---:|---:|---:|
| - | `embed_lr` | 94.8 [89.6, 98.7] | 93.1 | 0.070 | 0 |
| haiku | `llm_zeroshot` | 83.1 [74.0, 90.9] | 78.8 | 0.128 | 0.00044 |
| haiku | `llm_fewshot_knn` | 92.2 [85.7, 97.4] | 90.0 | 0.121 | 0.00035 |
| sonnet | `llm_zeroshot` | 87.0 [79.2, 93.5] | 83.5 | 0.143 | 0.00830 |
| sonnet | `llm_fewshot_knn` | 94.8 [89.6, 98.7] | 93.1 | 0.078 | 0.00636 |

**Decision:** use Haiku 5.5 (`claude-haiku-5-5`). Sonnet 5.5 scored 2.6–3.9 points higher on this 77-message pilot, but the intervals overlap heavily and it cost about 18 times more per call. The full plan needs roughly 5,000–8,000 calls, so Haiku keeps the run within the lean usage budget the PRD asks for. See docs/DECISIONS.md (D9).
