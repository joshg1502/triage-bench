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

## D18. Real institution names are redacted from CFPB narratives (stage 7)
CFPB narratives name the companies complained about (large US banks and payment apps).
Committing them in `data/vulnerability_candidates.csv` and `data/cfpb_llm_sample.csv`
would put real bank names in the repo, against §0. The loader replaces institution names
with `[BANK]` before anything is saved or sent to a model: the complaint's own company
(its name with suffixes such as "Inc." or "N.A." removed) plus a list of common US banks and
payment apps. CFPB already masks personal details as XXXX, so this follows its convention.
The sample was redrawn and the complaint LLM rerun after redaction; about $0.10
API-equivalent of earlier, unredacted calls was discarded. `tests/test_branding.py` scans
every tracked text file for real bank names. Card networks (Visa, Mastercard, American
Express) are allowed: Banking77 customers ask about them and intent names use them. Three
files are excluded from the scan because they must contain names to enforce the rule: the
redaction list itself, the tests, and `PRD.md` (the owner's spec).

## D19. CFPB sample is 14,862 rows, not 20,000 (stage 7)
The May and June 2026 archive exports hold 14,958 narratives in the three product families
(6,313 checking or savings, 5,875 credit card, 2,770 money transfer). All are used, less 96 duplicate texts (D21), leaving
14,862. That is enough for the evaluation, so no older exports were added, which would have mixed in older
complaints. Money transfer is therefore under-represented relative to an equal split.
Redaction also removed a label leak: before it, TF-IDF reached 84.3% on product family on
the test split, after it 81.5% (81.4% once duplicates were also removed, D21), because company names (for example a payment app) give the
product away. The reported numbers are the redacted ones.

## D20. Zero-shot LLM is the weakest complaint router (stage 7 finding)
On the 498-row CFPB test sample the zero-shot LLM scored 73.7% on product family and 27.1% on
issue, below both supervised baselines (TF-IDF 74.7% and 50.6% on the same rows). This is not
a parsing problem (0 errors). The LLM chooses plausible but non-CFPB labels: it over-uses
"Unauthorized transactions or other transaction problem" (108 of 498 predictions) and mixes
product-specific near-duplicates such as "Closing an account" and "Closing your account".
With institution names redacted, it files 93 of 166 money-transfer complaints under checking
or savings, because a complaint about a payment app reads like one about a bank account.
CFPB's issue taxonomy is a labelling convention that supervised models learn from 10,000
examples and a zero-shot prompt cannot. The prompt was not tuned after seeing these test
numbers. A few-shot variant tuned on the CFPB validation split is the obvious next step.

## D21. What the first full `verify` found, and the fixes (stage 9)
Running `verify` against the real results found four problems, all fixed before the final commit:

1. **Lost cache file (replies).** The 100-reply run reused 5 drafts and judgements from a 5-message
   pilot (`replies-pilot`) whose cache file was not kept, so those 5 could not be replayed. They
   were regenerated live (10 calls, $0.01). The policy invention rate moved from 8.0% (8/100) to
   7.0% (7/100); the README and `results/replies_eval.*` carry the new figure. Lesson: a run's
   cache must include every response it used; `report` now records the cache files and hashes
   in `run_manifest.json`, and `verify` fails on any gap.
2. **Duplicate CFPB narratives.** Consumers often file the same text more than once, and
   redaction (D18) made some narratives identical: 95 duplicate texts in 14,958 rows. That leaked
   text across splits and sent two identical prompts whose responses differed. The loader now
   keeps the earliest complaint per normalised text (14,862 rows); the CFPB evaluation was rerun.
3. **Latency rounding.** The cache stores latency to 0.1 ms while live predictions kept the raw
   value. `verify` compares latency columns to within 0.05 ms; everything else to 1e-9.
4. **Failed live calls in the self-consistency study.** 36 calls (the third sample for 36 of the
   300 few-shot messages, `fs-v2` sample 2) failed live and were therefore not cached. `verify`
   treats a replay miss as the failure it was and lists them. A miss that was not a live failure
   would change the results and fail the diff.

   **This changed a decision.** `agreement()` counted a failed sample as a disagreeing vote. With
   the failures dropped instead, self-consistency calibrates the few-shot classifier better than
   its stated confidence (ECE 0.065 against 0.074; on the 264 messages with all three samples,
   0.064 against 0.079), so validation should have chosen self-consistency for `llm_fewshot_knn`,
   not "stated". The test run used stated confidence. The recommended policy (`embed_lr`) and the
   headline do not depend on this, but the few-shot rows of `results/escalation.md` are for the
   stated-confidence variant. Correcting it needs a second live test run of the few-shot model
   with three samples per message (about 2,300 calls), which the test-once rule (§0) reserves
   for the owner's decision. The committed results and code are left as they ran so that
   `verify` reproduces them; the fix (drop failed votes) is the first item in "What I'd do next".
5. **Pilot cost counted twice.** The usage gate ran a 20-call pilot and then the full batch, which
   counted the pilot's responses again as cache hits, so each step's recorded API-equivalent cost
   was inflated by its pilot (for example, `test/llm_runs.json` few-shot $0.285 instead of
   $0.278; the showcase $0.0303 instead of $0.0151). The gate now reuses the pilot's results. The
   recorded costs were corrected by replaying from the cache; `verify` now checks them.
