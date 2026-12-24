# Changelog

## Unreleased
- Stage 1: scaffold, config, CLI skeleton, CI, Banking77 loading and leakage-safe splits.
- Stage 2: `tfidf_lr` and `embed_lr` with C tuned on validation; metrics, bootstrap CIs, ECE, McNemar with Holm correction, error analysis.
- Stage 3: LLM provider layer (mock, claude_code, anthropic, openai_compatible), JSONL response cache with live/replay/auto modes, usage gate, `llm_zeroshot` and `llm_fewshot_knn`; prompts and model chosen on validation.
- Stage 4: escalation analysis (selective-prediction curves, thresholds, hard rules), figures, `predict`, and the test-split lock.
