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
