# LLM confidence: stated vs self-consistency (validation)

300 stratified validation messages. Self-consistency draws 3 samples at the provider's default sampling (temperature cannot be set; see DECISIONS.md) and uses the share that agree with the first sample's label. The prediction is the same under both methods; only the confidence differs. The method with the lower ECE (15 bins) is used for the test run.

| Model | Accuracy | ECE (stated) | ECE (self-consistency) | Chosen |
|---|---:|---:|---:|---|
| `llm_zeroshot` | 81.0% | 0.066 | 0.163 | stated |
| `llm_fewshot_knn` | 92.3% | 0.074 | 0.087 | stated |
