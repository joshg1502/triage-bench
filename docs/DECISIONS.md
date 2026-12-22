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
