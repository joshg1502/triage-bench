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
