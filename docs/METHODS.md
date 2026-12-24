# Methods

How every number in `results/` is produced. Choices that departed from the PRD, or that
the PRD left open, are explained in [DECISIONS.md](DECISIONS.md).

## Data and splits

- **Banking77** (PolyAI, CC BY 4.0): 10,003 train and 3,080 test messages, 77 intents. It
  is downloaded as Parquet from Hugging Face; the SHA-256 of each file is recorded.
- Seven train rows that match a test text after case and whitespace normalisation are
  dropped (D1).
- **Validation**: 10% of train per intent (seed 42), carved before any modelling (D2). All
  tuning (hyperparameters, prompts, confidence method, thresholds, recommendation rule)
  used validation only.
- **Test**: used once. The live run is recorded in `results/test_lock.json`; a second live
  run warns loudly. LLMs were run on a stratified sample of 10 messages per intent (770);
  local models on the full test set and on the same 770, so every comparison with an LLM
  is on identical messages.

## Classifiers

| Name | Description |
|---|---|
| `tfidf_lr` | TF-IDF word 1-2 grams plus character 3-5 grams, logistic regression; C tuned on validation. |
| `embed_lr` | `BAAI/bge-small-en-v1.5` sentence embeddings (CPU), logistic regression; C tuned on validation. |
| `llm_zeroshot` | Claude Haiku 5.5 with the 77 intent names and one-line descriptions; structured JSON output with an enum of intents. |
| `llm_fewshot_knn` | As above, plus the 10 most similar **training** messages (by `embed_lr`'s encoder) as labelled examples. |
| `ensemble_agree` | Escalation policy only: uses the few-shot label when `embed_lr` agrees, otherwise escalates. |

LLM confidence is the model's stated probability. Self-consistency (agreement over three
samples at default sampling; temperature cannot be set, D7) was compared on 300
validation messages and was not better calibrated (`results/val/self_consistency.md`).

## Metrics and statistics

- **Accuracy and macro-F1** with 95% percentile bootstrap intervals (1,000 resamples of
  messages, seed 42).
- **ECE**: 15 equal-width confidence bins, weighted by bin size.
- **McNemar** tests for every pair of models on the same messages: exact binomial when
  there are fewer than 25 discordant pairs, otherwise chi-squared with continuity
  correction. p-values are Holm–Bonferroni corrected across all pairs.
- **Latency**: local models are timed on 200 messages after a warm-up call (mean and p95
  per message). LLM latency is wall-clock time per call through the Claude Code CLI, which
  includes process start-up, so it is not comparable with an API deployment (D8).
- **Cost**: API-equivalent USD per 1,000 messages, from the provider's own reported cost.
  The owner's runs went through a Claude subscription, so this is a planning figure, not a
  bill.
- Proportions with small counts (reply metrics, vulnerability recall and precision) use
  95% Wilson intervals.

## Escalation

For each classifier, the confidence threshold is the lowest one at which accuracy on the
messages it would automate is at least 97% on validation, which maximises coverage subject
to the target. Hard rules always escalate: a vulnerability signal, a formal complaint, or a
predicted intent in `config/always_human_intents.yaml`. Consequences are reported per
10,000 messages: automated, misrouted (automated with the wrong intent) and sent to agents.
The recommended policy is the cheapest whose validation coverage is within 1 point of the
best (D13), fixed before the test run.

## Reply drafting

The drafter gets the message, `embed_lr`'s predicted intent and the top 3 knowledge-base
articles by embedding similarity, and must cite article IDs or say a colleague will follow
up. A judge (same model, fixed rubric) splits each reply into claims and checks each against
the cited articles only. **Policy invention rate** = share of replies with any unsupported
policy claim (fees, limits, timings, eligibility, procedures, outcomes). 100 validation
messages, seed 42. Human agreement with the judge is Cohen's kappa on 30 replies labelled
by Joshua with `scripts/review_replies.py`.

## Complaints and vulnerability

- **CFPB**: narratives from the FOIA archive exports for May and June 2026 (D16); the three
  product families; issues under 1% of the sample collapsed into "Other"; 70/10/20 split
  stratified by family. TF-IDF (word 1-2 grams) and embedding baselines with C tuned on
  validation; the LLM is zero-shot on a stratified 500-row test sample, and the baselines
  are also scored on that sample.
- **Formal-complaint flag**: a keyword rule. Its flag rate on Banking77 validation
  approximates false positives; its rate on CFPB test narratives (all complaints)
  approximates recall.
- **Vulnerability flag**: keyword pre-filter OR LLM detector. Evaluated on 300 candidates
  hand-labelled by Joshua (D17), with recall as the headline metric. The LLM probability
  threshold is the highest that reaches recall 0.95 on the natural labelled messages,
  chosen in-sample and reported as optimistic. Synthetic messages are reported separately.

## Reproducibility

- Every LLM response is cached in `results/llm_cache/*.jsonl` with its prompt hash,
  template version, model ID, tokens and cost. The cache key is the provider, model,
  template version, prompt hash, temperature and sample index.
- `triage-bench verify` retrains the local models, replays every LLM call from the cache,
  recomputes every results file into a temporary directory and diffs it against
  `results/`. Local-model timings are copied, not recomputed, because they measure the
  machine.
- `results/run_manifest.json` records the git commit, package versions, model IDs, seeds,
  sample sizes, LLM spend, cache files and dataset hashes.
