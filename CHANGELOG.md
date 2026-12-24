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
- Follow-up: real institution names are redacted from CFPB narratives before saving or sending them to a model (D18); the sample is every distinct narrative in the May and June 2026 exports, 14,862 (D19, D21).

## Stage 8: Streamlit demo

- `app/streamlit_app.py`: free live path (`embed_lr` head plus keyword checks) that works with no key and no network beyond the encoder download; the escalate/automate decision with every reason; draft replies with citations; a Results tab.
- Ten showcase examples in `app/examples.yaml`, precomputed once with the full LLM pipeline (`triage-bench demo precompute --yes`) into `app/cache/showcase.json` and labelled "Precomputed with <model> on <date>".
- Optional visitor API key, held in session memory only.
- Deployment: `uv.lock` for Streamlit Community Cloud, `Dockerfile` for Hugging Face Spaces, `.streamlit/config.toml`. The model head is 111 KB; the encoder downloads on start.

## Stage 9: report, verify, README memo, METHODS and DECISIONS

- `triage-bench report` regenerates summaries, escalation, figures, `run_manifest.json`, the A/B sample-size file and the README's generated blocks.
- `triage-bench verify` retrains local models, replays every LLM call from the committed cache into a temporary directory, and diffs every results file (PASS/FAIL/SKIP per file).
- README written as a product memo; every number comes from a generated block and is tested against `results/`.
- `docs/METHODS.md`; `docs/DECISIONS.md` D14 to D19; repo-wide branding test.
