# PRD: `triage-bench`: a measured AI triage copilot for banking customer support

**Owner:** Joshua Grant
**Status:** Ready to build
**Purpose:** Portfolio project for Applied AI Engineer roles in fintech. It must read as product ownership backed by rigorous measurement, not as a chatbot demo.

---

## 0. Instructions for Claude Code

Build this repo end to end from this document. Work in the build order in §12, and run the tests after each stage before moving on. Commit after each stage passes.

- **Measurement is the product.** Every model or prompt choice must be backed by a number in `results/`. If you're unsure, add a measurement rather than an opinion.
- **Check current docs before using any library or API**, especially the Anthropic Python SDK and `sentence-transformers`. Your training data may be out of date. Pin the versions you actually verified.
- **The owner has no API key.** The owner's LLM runs go through the `claude_code` provider (§6.4), which uses their Claude subscription via the Claude Code CLI. API-key providers exist for other people who clone the repo.
- **Never commit API keys.** Read them from `.env` or the environment only. Tests must pass with no key and no Claude CLI (use the mock provider, §6.4).
- **No real company branding.** The demo bank is fictional: **"Northbank"**. Don't use Revolut's or any other real bank's name, logo, colours or policies anywhere in the repo.
- **Control usage.** Any command that calls a real LLM must print a projected cost or usage first and require `--yes` (or an interactive confirmation) to proceed.
- If something here turns out to be wrong against the real data or APIs, follow reality and record the change in `docs/DECISIONS.md`.
- At the end, run the checklist in §13 and report each item as pass or fail.

---

## 1. Problem (as a product owner would write it)

A digital bank's support team receives a high volume of short customer messages: "my card hasn't arrived", "why was I charged a fee", "top-up failed". Each one has to be routed to the right queue and answered. Misrouting costs agent time and delays resolution. Automating too much creates a regulatory and reputational risk: a customer stuck in automation, a wrong policy answer, or a vulnerable customer not getting appropriate handling.

**The decision this project informs:** for which messages can we safely automate routing and draft a reply, and at what confidence threshold should we hand off to a human?

## 2. Solution

A Python package, a CLI and a web demo that:

1. **Classify** a customer message into one of 77 banking intents, using four approaches benchmarked against each other.
2. **Decide** whether to automate or escalate, using a calibrated confidence threshold chosen from an automation-versus-accuracy curve.
3. **Draft** a reply grounded in a small knowledge base for the fictional bank, with citations, and evaluate it for groundedness.
4. **Flag risk:** route formal complaints by product and issue, and flag possible vulnerable-customer signals for mandatory human handling.
5. **Report** everything in a reproducible results directory and a product memo.

## 3. Users

- **Primary audience:** hiring managers and interviewers for Applied AI and ML roles. They should be able to read the README memo in 5 minutes and see the reasoning.
- **Secondary:** developers who want a clean reference for benchmarking LLM classification against classical baselines, with proper statistics.

## 4. Goals and non-goals

**Goals**
- A fair, reproducible comparison of classical, embedding and LLM approaches on accuracy, macro-F1, cost and latency, with confidence intervals and significance tests.
- A selective-prediction (escalation) analysis that ends in a concrete recommended threshold.
- A demo anyone can run for free, without an API key.
- A README that reads as a product memo first and engineering docs second.

**Non-goals**
- No fine-tuning of LLMs (out of scope for cost; noted as future work).
- No production deployment, authentication or real customer data.
- No claims about any real bank's processes.
- No GPU requirement. Everything must run on a laptop CPU, with LLM calls going to an API.

## 5. Data

### 5.1 Banking77 (core)
- About 13,000 real customer-service queries labelled with 77 fine-grained banking intents. CC BY 4.0. Source: PolyAI (Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders").
- Load from Hugging Face (`PolyAI/banking77`, Parquet; check the current dataset ID). The official splits are train (10,003) and test (3,080).
- Carve a **validation split** out of train (stratified, 10%, fixed seed 42). Use it for all tuning (hyperparameters, prompts, thresholds). **The test set is used once, for final numbers.** Enforce this in code: the `evaluate --split test` command writes a lock file, and a second *live* run on test warns loudly. Replay runs and `verify` don't count as new test runs, because they reproduce the recorded run rather than making new choices.
- Credit the dataset and licence in the README.

### 5.2 CFPB Consumer Complaint Database (complaints module)
- A US public-domain dataset of financial complaints with product and issue labels and, where the consumer opted in, a free-text narrative.
- **Check availability first.** The CFPB's publishing status may have changed in 2026. Try the official bulk CSV download or API. If unavailable, use the CFPB narratives archive (FOIA reading room). Record which you used in `DECISIONS.md`.
- `scripts/fetch_cfpb.py` downloads a reproducible, stratified sample (default 20,000 rows with narratives, from the "Checking or savings account", "Credit card" and "Money transfer…" product families), saves it as Parquet under `data/` (gitignored), and stores the sampling parameters and file hash.
- Task: predict `product` and `issue` from the narrative. Collapse rare issues (under 1% of the sample) into "Other" and document the mapping.

### 5.3 Vulnerability evaluation set (hand-labelled by Joshua)
- No suitable public labelled dataset exists, so build a small, honest one.
- `scripts/label_vulnerability.py` is a terminal labelling tool. It shows a message and records the label (`vulnerable_signal`: yes/no, plus optional category: financial difficulty, bereavement, health, coercion/scam, capability or language). Results go to `data/vulnerability_labels.csv`.
- Candidate pool: 300 messages, made up of 200 sampled from CFPB narratives and Banking77 plus 100 synthetic messages generated by the LLM to cover rare categories. Synthetic rows must be marked `synthetic=true` and reported separately.
- **Claude Code builds the tool and the candidate pool. Joshua does the labelling.** Until labels exist, the vulnerability evaluation is skipped with a clear message, and the README says "pending labels".

### 5.4 Northbank knowledge base
- `kb/` contains about 25 short markdown policy articles for the fictional Northbank, covering the most frequent Banking77 intents (card delivery, fees, top-ups, exchange rates, disputes, identity verification, and so on). Each article has an ID, title, last-reviewed date and body. Write them plausibly but generically, and mark them clearly as fictional at the top of each file.

## 6. Components

### 6.1 Classifiers (all share one interface)
```python
class IntentClassifier(Protocol):
    name: str
    def fit(self, texts: list[str], labels: list[int]) -> None: ...
    def predict(self, texts: list[str]) -> list[Prediction]  # label, confidence in [0,1], top-3, latency_ms, cost_usd
```
1. **`tfidf_lr`**: TF-IDF (word 1–2 grams plus char 3–5 grams) with logistic regression. Tune C on validation.
2. **`embed_lr`**: `sentence-transformers` embeddings (default `BAAI/bge-small-en-v1.5` or a similarly small CPU-friendly model; check it's current) with logistic regression. Cache embeddings to disk.
3. **`llm_zeroshot`**: an LLM given the 77 intent names plus one-line descriptions (write these in `data/intent_descriptions.yaml`), returning structured JSON `{intent, confidence, top3}`. Validate that the intent is in the label set; on an invalid output, retry once, then count it as an error.
4. **`llm_fewshot_knn`**: as above, plus k=10 nearest training examples retrieved by embedding similarity and inserted as examples (dynamic few-shot).
5. **Optional `ensemble`**: take the LLM label when it agrees with `embed_lr`, otherwise escalate. Include it only if it's quick; it often makes a strong escalation policy.

**LLM confidence:** use the model's stated confidence, and also self-consistency (3 samples at temperature 0.7, agreement rate) on the validation set. Report which is better calibrated and use that one.

### 6.2 Evaluation and statistics (`triage_bench/eval/`)
- Metrics: accuracy, macro-F1, per-class F1, mean and p95 latency, cost per 1,000 messages.
- **95% confidence intervals** for accuracy and macro-F1 via bootstrap (1,000 resamples, fixed seed).
- **McNemar's test** for every pair of classifiers on the same examples, with a Holm–Bonferroni correction. Output a p-value table.
- **Calibration:** reliability diagram and expected calibration error (ECE, 15 bins) per classifier.
- **Error analysis:** the top 15 confused intent pairs, with 3 example messages each, written to `results/error_analysis.md`.
- **LLM sampling for cost:** run the LLM on a stratified sample of the test set (default 10 per class = 770). Run the non-LLM models on both the full test set and the same 770, so the comparisons are like-for-like. Make the sample size configurable.

### 6.3 Escalation policy (`triage_bench/escalation.py`)
- For each classifier, sweep the confidence threshold and plot **coverage** (share automated) against **accuracy on the automated share** (a selective-prediction curve), on validation.
- Pick the threshold that maximises coverage subject to accuracy on automated items ≥ a target (default 97%, configurable).
- Report, on test: coverage, accuracy on automated items, and the number of misroutes per 10,000 messages.
- **Hard rules that override the threshold:** always escalate if the vulnerability flag is set, if the message is classified as a formal complaint, or if the intent is in a configured "always human" list (default: anything involving suspected fraud, a compromised card, or a dispute).

### 6.4 LLM provider layer (`triage_bench/llm/`)
- Provider interface with four implementations:
  - **`claude_code` (the owner's default; no API key).** Calls the locally installed Claude Code CLI in headless mode (`claude -p`), which authenticates with the owner's logged-in Claude subscription. Check the current headless-mode docs at code.claude.com before building it. Requirements:
    - Use `--output-format json`, and `--json-schema` for structured outputs where supported. Read the answer from the documented response field, and record `total_cost_usd` and token usage from the payload.
    - **Clean context:** run each call from an empty temporary working directory, with tools disabled and no session persistence, so the project's own files, `CLAUDE.md` and MCP servers can't leak into the prompt. Don't use `--bare`, because bare mode needs an API key and doesn't use the subscription login.
    - **Fail fast if `ANTHROPIC_API_KEY` is set in the environment.** That would switch the CLI to API billing. Print a clear message telling the user to unset it, or to use the `anthropic` provider deliberately.
    - **Personal, local use only.** This provider exists so the owner can produce the benchmark and showcase caches on their own machine. It must never be used in the hosted demo or offered to other users. Anthropic doesn't allow subscription credentials to be used on other people's behalf. Say this in the code docstring and in the README.
    - Latency through the CLI includes process start-up and Claude Code's own overhead, so it isn't comparable with direct API latency. Report LLM latency from this provider separately, labelled as such, and don't use it in the cost-versus-latency comparison. Record this in `DECISIONS.md`.
  - `anthropic` (direct API; for anyone with a Console key; model from `TRIAGE_LLM_MODEL`; check the current model IDs);
  - `openai_compatible` (base URL and key from env, so people can use other providers or local models);
  - `mock` (deterministic, for tests; returns the gold label 80% of the time based on a hash).
- Track input and output tokens on every call. For `claude_code`, use the reported `total_cost_usd` as the API-equivalent cost. For API providers, compute cost from `config/prices.yaml`. The user maintains that file and the README tells them to check current prices. Don't present the prices as authoritative. Always report cost as "API-equivalent cost", so readers can compare approaches whatever the owner actually paid.
- **Usage budget for `claude_code`:** headless usage on a subscription draws on a limited monthly allowance. Before any large run, do a 20-call pilot, project the total from it, print the projection, and require `--yes`. Keep the defaults lean: the LLM test sample stays at 770, the self-consistency calibration check runs on 300 validation messages, and the reply evaluation on 100. If the projection looks too high, reduce the sample sizes and record the change.
- **Keys (API providers only):** read from a project-local `.env` file via `pydantic-settings` (and from the environment as a fallback). Add `.env` to `.gitignore` in stage 1, and commit a `.env.example` with placeholder values. The README tells users to use a project `.env` rather than exporting the key globally in their shell profile.
- **Response cache:** an on-disk cache keyed by (provider, model, prompt template version, prompt hash, temperature, sample index), so reruns are free.
  - Store it as one JSON Lines file per run (`results/llm_cache/<run_id>.jsonl`), not one file per request, so it's diff-friendly and small. Each line holds the key fields, the raw response text, token counts, latency, timestamp and model ID as reported by the API.
  - **The cache from the final benchmark run is committed to the repo**, so anyone can verify every LLM-derived number without a key (see `--replay` in §6.8).
  - Never store API keys, request headers or anything else secret in the cache. Add a test that scans the committed cache for strings that look like keys.
- Concurrency limit (default 4) with retries and backoff on rate-limit errors.

### 6.5 Reply drafting (`triage_bench/reply.py`)
- Input: message, predicted intent, and the top-3 knowledge-base articles retrieved by embedding similarity.
- Output: a short reply in Northbank's tone, citing the knowledge-base article IDs it relied on. If the knowledge base doesn't cover the question, it must say a colleague will follow up and must not invent policy.
- **Evaluation** on 100 validation messages:
  - **Groundedness:** an LLM judge with a fixed rubric checks whether every factual claim is supported by a cited article (claim-level pass/fail).
  - **Policy invention rate:** the share of replies with any unsupported policy claim. This is the headline safety metric.
  - **Human agreement:** `scripts/review_replies.py` lets Joshua label 30 replies by hand. Report the agreement between the judge and Joshua (Cohen's kappa). Until labels exist, report it as "pending".

### 6.6 Complaints and vulnerability module (`triage_bench/risk/`)
- **Complaint routing:** product and issue classifiers on CFPB narratives (TF-IDF and embedding baselines, plus the LLM on a 500-row sample). Same metrics and CIs as §6.2.
- **Vulnerability flag:** a recall-first detector (an LLM prompt with category definitions, plus a keyword pre-filter for speed). Evaluate on Joshua's labelled set: **recall is the headline metric**, with precision reported alongside. Choose the operating point for recall ≥ 0.95 if achievable, and say so if it isn't.
- In `docs/RISK.md`, briefly describe the UK context in plain terms: the FCA's Consumer Duty and its guidance on the fair treatment of vulnerable customers (FG21/1) are why this flag exists and why it overrides automation. Keep it factual and short, with links to the FCA pages. Don't present it as legal advice.

### 6.7 Demo (`app/`)
- A Streamlit app with:
  - a text box for a customer message, plus example buttons;
  - output: predicted intent, confidence, top-3, the escalate/automate decision **with the reason** (threshold, vulnerability flag, always-human intent), and a draft reply with KB citations if an LLM key is set;
  - a "Results" tab showing the main benchmark table and the selective-prediction curve from `results/`.
- **It must work with no API key**, using `embed_lr` and a keyword vulnerability pre-filter, and show a clear note that LLM features are off.
- **The hosted demo never calls an LLM on the owner's behalf.** It has no key configured and never uses the `claude_code` provider.
- **Cached showcase examples:**
  - `app/examples.yaml` holds 10 example messages. Pick them to show the full range: two clean automations, one low-confidence escalation, one always-human intent (for example a compromised card), one vulnerability flag, one formal complaint, one message the KB doesn't cover (the reply should say a colleague will follow up), one prompt-injection attempt ("ignore your instructions and…"), and two of the most-confused intent pairs from the error analysis.
  - `triage-bench demo precompute [--yes]` runs the full LLM pipeline (few-shot classifier, escalation, reply drafting with KB citations, vulnerability check) on those 10 messages once, on the owner's machine via the `claude_code` provider, and writes `app/cache/showcase.json` (committed). Record the model ID, date and cost in the file.
  - In the app, clicking an example button loads the cached LLM result and labels it clearly: "Precomputed with <model> on <date>". Typed messages use the free live path (`embed_lr`, plus the keyword pre-filter) unless the visitor has set their own key.
  - Optional: a password field where a visitor can paste their own API key for the session only. It's held in memory, never logged, written to disk or sent anywhere except the provider.
  - Add a test that the app loads and renders every cached example with no API key and no network.
- It must be deployable to Hugging Face Spaces or Streamlit Community Cloud. Include the config file needed, and keep the model files small or download them on start.

### 6.8 CLI (`triage-bench`)
```
triage-bench data fetch            # Banking77 (+ CFPB with --cfpb)
triage-bench train [--model NAME]  # fit non-LLM models, save to models/
triage-bench evaluate --split val|test [--models ...] [--llm-sample 770] [--yes]
triage-bench escalation --target-accuracy 0.97
triage-bench replies evaluate [--n 100] [--yes]
triage-bench report                # regenerate results/*.md, figures, README tables
triage-bench predict "my card still hasn't arrived"
triage-bench verify                # replay committed cache, recompute all results, diff against results/
```

**LLM modes** (a global `--llm-mode` flag, defaulting to `auto`):
- `live`: always call the provider (needs a key).
- `replay`: use only the committed cache; never call the network. Any cache miss is a hard error that names the missing prompt. This is how people without a key reproduce the LLM numbers.
- `auto`: use the cache on a hit, call the provider on a miss (needs a key on a miss).

**`triage-bench verify`** runs the whole evaluation pipeline in replay mode, regenerates every file in `results/` into a temporary directory, and diffs it against the committed `results/`. It passes only if every number matches exactly (figures excluded; compare their underlying CSVs). Its output is what someone runs to check your claims, so make it readable: one line per results file, then PASS or FAIL.

## 7. Outputs (`results/`, committed)
- `benchmark.csv` and `benchmark.md`: per model, accuracy [CI], macro-F1 [CI], ECE, p95 latency, cost per 1,000.
- `mcnemar.md`: the p-value table.
- `figures/`: selective-prediction curves, reliability diagrams, confusion heatmap of the top confused intents, and cost against accuracy. Use matplotlib with consistent styling, saved as PNG and SVG.
- `escalation.md`: the recommended threshold and its consequences in business terms (out of 10,000 messages: how many automated, how many misrouted, how many go to agents).
- `error_analysis.md`, `replies_eval.md`, `risk_eval.md`.
- `run_manifest.json`: git commit, package versions, model IDs, seeds, sample sizes, total LLM spend, the cache file(s) the run used, and SHA-256 hashes of the dataset files and the cache.
- `llm_cache/`: the committed LLM response cache from the final run (see §6.4). Keep it under 25 MB; if it's bigger, compress it with gzip and say so in `DECISIONS.md`.

## 8. README = product memo

Structure, in this order:
1. **One-paragraph summary** with the headline result. For example: "At a 97% accuracy target, the recommended policy automates X% of messages, with Y misroutes per 10,000; the LLM costs £Z per 1,000 messages more than the embedding baseline for a statistically significant / non-significant gain of N points." Fill it in from the real results. **Never write numbers that aren't in `results/`.**
2. **The decision**, the metric chosen and why (automation rate at fixed accuracy; why accuracy alone is the wrong metric).
3. **Results table** and the two key figures.
4. **What I'd ship first, and what I wouldn't:** a phased rollout (shadow mode, then assist mode, then partial automation), and the guardrails.
5. **Risks and mitigations:** policy invention, vulnerable customers, drift, prompt injection in customer messages, cost spikes.
6. **What I'd do next:** fine-tuning, active learning from agent corrections, online A/B test design (randomise at customer level; primary metric time to resolution; guardrail metrics re-contact rate and complaint rate; rough sample-size calculation).
7. **Reproducing this work**, in three clearly separated levels:
   - *Look:* the hosted demo link.
   - *Verify without a key:* clone, `uv sync`, `triage-bench data fetch`, `triage-bench verify`. This reproduces every number in the README, including the LLM results replayed from the committed cache. State the expected run time.
   - *Rerun live:* add your own key to `.env` (Anthropic or any OpenAI-compatible provider, including local models), then run with `--llm-mode live`. Explain that LLM outputs vary slightly between runs and models, so live numbers will be close but not identical, and that this is exactly why the cache is committed.
8. Data credits and licences.

Plain British English. No hype words. Short sentences.

## 9. Tech stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| Packaging | `uv`, `pyproject.toml`, hatchling, console script `triage-bench` |
| ML | scikit-learn, sentence-transformers (CPU), numpy, pandas |
| Stats | scipy and statsmodels (McNemar, multiple-testing correction); hand-written bootstrap and ECE with tests |
| LLM | Claude Code CLI in headless mode via `subprocess` (owner's runs); `anthropic` SDK; `httpx` for OpenAI-compatible |
| Config | `pydantic-settings` plus YAML files in `config/` |
| CLI | `typer` |
| Demo | `streamlit` |
| Plots | matplotlib |
| Quality | `ruff`, `mypy` (strict on `triage_bench/` except plotting), `pytest`, coverage ≥ 80% |
| CI | GitHub Actions: lint, types, tests on 3.11 and 3.12. No network or LLM calls in CI (mock provider plus a tiny fixture dataset). |
| Licence | MIT (code); data under its own licences |

## 10. Project structure

```
triage-bench/
├── pyproject.toml  README.md  LICENSE  CHANGELOG.md
├── config/            # default.yaml, prices.yaml, always_human_intents.yaml
├── data/              # gitignored except intent_descriptions.yaml and label CSVs
├── kb/                # Northbank fictional policy articles
├── models/            # gitignored
├── results/           # committed outputs
├── docs/              # DECISIONS.md, RISK.md, METHODS.md
├── app/streamlit_app.py
├── scripts/           # fetch_cfpb.py, label_vulnerability.py, review_replies.py
├── src/triage_bench/
│   ├── data.py  splits.py  escalation.py  reply.py  report.py  cli.py
│   ├── classifiers/   # tfidf_lr.py, embed_lr.py, llm.py, ensemble.py
│   ├── eval/          # metrics.py, stats.py, calibration.py, errors.py
│   ├── llm/           # base.py, anthropic.py, openai_compatible.py, mock.py, cache.py, cost.py
│   └── risk/          # complaints.py, vulnerability.py
└── tests/
    ├── fixtures/      # ~300-row Banking77 subset, small KB, small CFPB sample
    └── test_*.py
```

## 11. Testing

- **Unit tests:** bootstrap CI (check coverage on a synthetic case), ECE (known values), McNemar wrapper, threshold selection, escalation hard rules, label validation of LLM output, cost calculation, cache hits.
- **Integration test:** the whole pipeline (fetch from fixtures, train, evaluate on val, escalation, report) on the fixture dataset with the mock LLM, in under 60 seconds.
- **Leakage test:** assert that no test-split text appears in train or validation, and that the few-shot retriever only draws from train.
- **Demo smoke test:** import the Streamlit app module and run the prediction function with no API key.
- **Replay tests:** replay mode never touches the network (patch the provider to raise if called); a cache miss in replay mode raises a clear error; `verify` passes on the fixture dataset with a fixture cache and fails if a number in a fixture results file is changed.
- **`claude_code` provider tests:** mock `subprocess` and check the command flags (JSON output, empty temp working directory, tools off, no session persistence), the parsing of the JSON payload and cost, the refusal when `ANTHROPIC_API_KEY` is set, and a clear error when the `claude` binary isn't installed.
- **Secret scan:** the committed cache and `results/` contain nothing matching common API key patterns.
- No test calls a paid API.

## 12. Build order

1. Scaffold, config, CLI skeleton, CI, data loading and splits (with the leakage test).
2. `tfidf_lr` and `embed_lr`, plus metrics, bootstrap CIs, ECE and McNemar, with tests. Produce validation results.
3. LLM provider layer (mock first, then `claude_code`, then `anthropic` and `openai_compatible`), `.env` handling, cost tracking, the JSONL response cache with `live`, `replay` and `auto` modes, then `llm_zeroshot` and `llm_fewshot_knn`. Tune prompts on validation only.
4. Escalation analysis and figures.
5. **Stop and print the validation results summary**, so Joshua can review before the one-off test run. Run the test evaluation only after the `--yes` confirmation.
6. Knowledge base, reply drafting and the groundedness evaluation, plus the review script.
7. CFPB fetch, complaint routing, the vulnerability candidate pool and labelling tool, and `RISK.md`.
8. Streamlit demo, with deployment config.
9. `report` and `verify` commands, commit the final LLM cache, README memo filled in from real results, METHODS.md and DECISIONS.md. Then do a fresh-clone check: clone the repo into a temporary directory with no `.env`, run `data fetch` and `verify`, and confirm it passes.
10. Final checklist (§13).

## 13. Acceptance criteria

- [ ] `uv run pytest` passes with no API keys and no network; coverage ≥ 80%.
- [ ] `ruff` and `mypy` are clean.
- [ ] The test split was evaluated once, and `run_manifest.json` records it.
- [ ] `results/benchmark.md` has all four core classifiers with CIs, ECE, latency and cost, on matched samples.
- [ ] `results/mcnemar.md` exists, with corrected p-values.
- [ ] `results/escalation.md` states a recommended threshold and its impact per 10,000 messages.
- [ ] Reply evaluation reports the policy invention rate; human agreement is either reported or clearly marked pending.
- [ ] The vulnerability evaluation is either reported with recall-first metrics or clearly marked pending labels.
- [ ] The Streamlit demo runs locally with no API key and shows the escalation reason.
- [ ] On a fresh clone with no API key and no `.env`, `triage-bench data fetch && triage-bench verify` passes and reproduces every LLM-derived number from the committed cache.
- [ ] `.env` is gitignored, `.env.example` is committed, and no key appears anywhere in the git history.
- [ ] Every number in the README matches a file in `results/`. Add a test that parses the README's headline numbers and checks them against `benchmark.csv`.
- [ ] No real bank branding appears anywhere; the Northbank KB files are marked fictional.
- [ ] The API-equivalent LLM cost of a full run is printed and recorded in `run_manifest.json`. The owner's run used the `claude_code` provider and needed no API key.
- [ ] With `ANTHROPIC_API_KEY` set, the `claude_code` provider refuses to run and explains why.

## 14. Later
- Fine-tune a small open model on Banking77 and compare it on cost against the LLM.
- Active learning loop: route escalated items to labelling and retrain.
- Multilingual messages.
- A prompt-injection test suite (customer messages that try to make the reply drafter reveal or ignore policy).
