# Changelog

## Unreleased
- Stage 1: scaffold, config, CLI skeleton, CI, Banking77 loading and leakage-safe splits.
- Stage 2: `tfidf_lr` and `embed_lr` with C tuned on validation; metrics, bootstrap CIs, ECE, McNemar with Holm correction, error analysis.
- Stage 3: LLM provider layer (mock, claude_code, anthropic, openai_compatible), JSONL response cache with live/replay/auto modes, usage gate, `llm_zeroshot` and `llm_fewshot_knn`; prompts and model chosen on validation.
- Stage 4: escalation analysis (selective-prediction curves, thresholds, hard rules), figures, `predict`, and the test-split lock.

## Stage 5: validation review and one-off test run

- Validation summary reviewed by the owner before any test-set run.
- Test run (Haiku 5.5 via claude_code, run id `test-haiku`): LLMs on a stratified 770-message sample, local models on the full 3,080 and on the same sample. Lock written to `results/test_lock.json`.
- Test escalation report written; `embed_lr` at 0.529 reached 96.8% accuracy on automated messages on test, just under the 97% target set on validation.

## Stage 6: knowledge base, reply drafting and groundedness evaluation

- 25 fictional Northbank KB articles in `kb/`, each marked fictional.
- `reply.py` (retrieval, drafting, judge rubric) and `replies_eval.py`; `triage-bench replies evaluate`.
- `scripts/review_replies.py` for the 30-reply human review; agreement reported as pending until labelled.
- Validation result: policy invention rate 8.0% [4.1, 15.0] on 100 replies.

## Stage 7: complaints, vulnerability pool and labelling tool, RISK.md

- CFPB loader for the FOIA narratives archive (the live database no longer publishes narratives; D16), reproducible family-stratified sample, complaint routing (TF-IDF, embeddings, LLM on 500 rows).
- Vulnerability flag: keyword pre-filter plus LLM detector; candidate pool builder (200 sampled + 100 synthetic); `scripts/label_vulnerability.py`; recall-first evaluation.
- Formal-complaint keyword flag, measured on Banking77 and CFPB.
- `triage-bench risk pool` and `triage-bench risk evaluate`; `results/risk_eval.md`; `docs/RISK.md`.
- Pending: the CFPB archive files (manual browser download), then the pool, complaint results, and Joshua's labels.
