# Decisions

Where reality differed from the PRD, or the PRD left a choice open, it is recorded here.

## D1. Train rows that duplicate test texts are dropped (stage 1)
Banking77 has no exact train/test text overlap, but 7 train rows match a test text once
case and whitespace (including runs of internal spaces) are normalised, for example
"Where can I use my card?". Those 7 train rows are dropped before the validation split
is carved, so the leakage test can assert that no normalised test text appears in train or validation. The official test split is
unchanged (3,080 rows).

## D2. Validation split is a hand-written stratified 10% (stage 1)
Per class, `max(1, round(0.1 × n))` rows go to validation, chosen with
`numpy.random.default_rng(42)`. This is equivalent to a stratified 10% split on the real
data, and it also works on the tiny test fixture, where scikit-learn's stratified splitter
refuses a validation set smaller than the number of classes.

## D3. Dependency versions (stage 1)
Versions checked on PyPI on 2026-12-22. scikit-learn ≥1.10 and scipy ≥1.18 need Python
3.12, so the lower bounds in `pyproject.toml` stay loose for Python 3.11 support and
`uv.lock` pins the exact versions resolved for each Python version. CPU-only torch wheels
are used on Linux so CI and hosted demos stay small.

## D4. Logistic regression uses `alpha = 1/C` where available (stage 2)
scikit-learn 1.10 deprecates `C` in `LogisticRegression` in favour of `alpha = 1/C`, which
gives identical results. Python 3.11 resolves an older scikit-learn that only has `C`, so
`make_logreg` uses whichever the installed version supports. Config and reports still
talk about `C`.

## D5. `embed_lr` C grid extended (stage 2)
The first grid (0.3–30) peaked at its edge, C=30. The grid was extended to 1–300; C=30
stayed best (val accuracy 92.9% against 92.6% at C=100), so it is an interior optimum.
Tuning results are in `results/val/tuning.csv`.

## D6. Local-model latency is measured separately and is not replayed (stage 2)
Latency for `tfidf_lr` and `embed_lr` is wall-clock time on the owner's laptop CPU (Apple
M3 Pro), one message at a time with the embedding cache off, over the first 200 messages
after one warm-up call. It is stored in `timing.csv`, not in the prediction files, because it
cannot be reproduced exactly. `verify` reports it but does not require it to match.

## D7. Self-consistency uses default sampling, not temperature 0.7 (stage 3)
The PRD asks for 3 samples at temperature 0.7. Neither Claude provider can set it: the
Claude Code CLI has no temperature flag (checked against the installed CLI's `--help` and the
headless docs on 2026-12-22), and the Claude API rejects `temperature`, `top_p` and `top_k` on
every model from API version `2026-10-21`. Self-consistency therefore draws 3 samples at the
provider's default sampling, which is stochastic. The cache key still includes temperature
(recorded as `default`) so a provider that supports it can be added later. The first sample
is the prediction under both methods; only the confidence differs, so the comparison
isolates calibration.

## D8. `claude_code` latency is reported separately (stage 3)
Latency through the Claude Code CLI includes process start-up and Claude Code's own
overhead (seconds per call), so it is not comparable with direct API latency or with local
models. Benchmark rows label it "claude_code CLI wall-clock (incl. process start-up; not
comparable)", and the cost-against-accuracy figure does not use it.

## D9. LLM model: Claude Haiku 5.5 (stage 3)
A 77-message validation pilot compared Haiku 5.5 and Sonnet 5.5 through `claude_code`
(`results/val/model_selection/README.md`). Sonnet was 2.6–3.9 points more accurate, inside
overlapping 95% intervals, at about 18 times the API-equivalent cost per call. The full plan
needs about 5,000–8,000 calls, so Haiku is the default. The CLI alias `haiku` resolved to
`claude-haiku-5-5`, the ID recorded in every cache line.

## D10. Reasoning effort `low` for classification (stage 3)
Haiku 5.5 thinks by default (adaptive thinking cannot be fully disabled through the CLI).
Classification calls use `--effort low` (API: `output_config.effort = "low"`), which kept
output to ~300 tokens per call in the pilot. Effort was not swept further; that is listed as
future work.

## D11. Structured output constrains intents with an enum (stage 3)
The JSON schema lists the 77 intent names as an `enum`, so structured output should only
produce valid labels. The label-set validation and single retry from the PRD are still
implemented and tested, as a second line of defence (for example for OpenAI-compatible
endpoints that ignore the schema).

## D12. Prompt tuning: intent descriptions v2 (stage 3)
v1 zero-shot scored 78.5% on validation; error analysis showed descriptions that
contradicted Banking77's own conventions (for example `get_physical_card` is about finding
the card PIN). 14 descriptions were rewritten from **training** examples (v2). On all 1,001
validation messages zero-shot rose to 83.6% (non-overlapping 95% intervals); few-shot moved
from 92.7% to 92.5% (noise). Both use v2. Self-consistency looked marginally better calibrated
for few-shot under v1 (ECE 0.074 against 0.076) but worse under v2 (0.087 against 0.074), so
both classifiers use stated confidence, and the test run needs one call per message.
Records: `results/val/prompt_tuning/`.

## D13. Recommended escalation policy: cheapest within 1 point of coverage (stage 4)
The PRD picks a threshold per classifier; it does not say how to pick between classifiers.
On validation `ensemble_agree` automated 92.6% against `embed_lr`'s 92.2% (4 messages of
1,001) while needing an LLM call per message, and with the always-human rule the two tie.
The recommendation rule is therefore: the cheapest policy whose validation coverage at the
target is within `escalation.coverage_tolerance` (1 point) of the best. It was set before the
test run, so the test cannot influence the choice.

## D14. Test result against the recommendation (stage 5)
On test, `embed_lr` at 0.529 reached 96.8% accuracy on automated messages, just under the
97% target. `ensemble_agree` reached 97.4%. The recommendation was not changed, because
switching after seeing test results would be selection on the test set. The README reports
the shortfall and the need for a safety margin.

## D15. Knowledge base and reply evaluation design (stage 6)
- 25 fictional Northbank articles cover 72 of the 77 intents. Five are left uncovered on
  purpose (`age_limit`, `country_support`, `fiat_currency_support`,
  `supported_cards_and_currencies`, `visa_or_mastercard`) so the "a colleague will follow
  up" path is exercised. Each article lists the intents it covers in its front matter; this
  is used only to report deferral by coverage, never by the drafter.
- The predicted intent passed to the drafter comes from `embed_lr` (the recommended
  policy), not the gold label. Retrieval uses the message plus the predicted intent name.
- Replies are evaluated on validation only (100 messages, seed 42). The test set is not used.
- The judge sees only the articles the reply cited, so "supported" means "supported by a
  cited article", as §6.5 asks. Citations written inline as `[NB-xxx]` count even if they
  were left out of the JSON list.
- The judge uses the same model as the drafter (Haiku 5.5). A stronger judge would cost more
  and still need checking against a person; the 30-reply human review measures the judge
  directly. Known judge errors are visible in `results/replies_eval.md` (one reply was flagged
  for "A colleague will follow up", which the rubric says is always supported).
- Proportions use 95% Wilson intervals, which behave better than the bootstrap for small
  counts and rates near 0.

## D16. CFPB data source: the FOIA narratives archive, downloaded by hand (stage 7)
Checked on 24 December 2026. The live bulk CSV (`files.consumerfinance.gov/ccdb/
complaints.csv.zip`, updated daily) is still published, but **it no longer has the
"Consumer complaint narrative" column**, and the search API no longer returns
`complaint_what_happened`. The CFPB stopped publishing narratives on 14 August 2026 and
moved those published before then to the FOIA reading-room "Consumer Complaint Database
Narratives Archive" (21 fixed ZIP exports, December 2011 to August 2026). That archive is
the PRD's named fallback, and because its files are fixed it is more reproducible than the
live database ever was. Its host (Akamai) refuses scripted downloads ("Access Denied", even
with browser headers), so the owner downloads the exports in a browser into
`data/cfpb/raw/`, and `triage-bench data fetch --cfpb` (or `scripts/fetch_cfpb.py`)
samples from them. The manifest records the file names and SHA-256 hashes.
Consequences:
- Only current product names are used ("Checking or savings account", "Credit card",
  "Money transfer, virtual currency, or money service"), so labels mean the same thing
  across the sample.
- The 500-row LLM evaluation sample is committed as `data/cfpb_llm_sample.csv` (CFPB data
  is public domain), so the complaint-LLM numbers replay from the cache on a fresh clone
  without the archive. The TF-IDF and embedding baselines need the archive to retrain.
- TF-IDF on CFPB uses word 1-2 grams only: character n-grams on 14,000 long narratives were
  too slow for the benefit.

## D17. Vulnerability candidate pool design (stage 7)
- 100 CFPB narratives (training split only, so no complaint-routing test narrative is
  reused) and 100 Banking77 training messages. In each source, half are random and half are
  keyword pre-filter hits. Random sampling alone would give very few positives (both
  datasets are mostly routine), so recall could not be measured. The stratum is recorded,
  and the README says precision on this enriched set is not precision on live traffic.
- 100 synthetic messages: 15 for each of the five categories plus 25 hard negatives
  (messages a keyword filter would wrongly flag). They are marked `synthetic=true` and
  reported separately.
- The labelling tool hides the source, stratum and keyword hits, so they can't bias labels.
- The pool is shuffled once with seed 42, so labelling order doesn't follow the source.
- The LLM probability threshold for recall >= 0.95 is chosen on the same labels it is
  scored on (there are too few to split), and the report says this is optimistic.
