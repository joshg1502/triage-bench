# triage-bench: a measured AI triage copilot for banking support

Northbank is a fictional bank. The customer messages are real (Banking77 and CFPB
complaints); the bank, its policies and its knowledge base are invented.

**Live demo: [triage-bench.streamlit.app](https://triage-bench.streamlit.app)** (no API key
needed; type a customer message or pick an example).

## Summary

<!-- results:headline -->
At a 97% accuracy target set on validation, the recommended policy (`embed_lr` at confidence threshold 0.529) automates **93.2%** of test messages with **299 misroutes per 10,000**; accuracy on the automated messages was 96.8%, just under the target. With the always-human rules it automates 83.1%. The few-shot LLM classifier is 1.8 points more accurate than the embedding baseline (95.2% against 93.4% on the same 770 test messages), a non-significant gain (Holm-corrected McNemar p = 0.09), at about $0.36 per 1,000 messages (API-equivalent) and 2.2 s per message through the Claude Code CLI.
<!-- /results:headline -->

The cheap model is the right default. An LLM is worth adding only where a measured gain
justifies its cost and latency, and only behind guardrails that send fraud, complaints and
vulnerable customers to a person.

## The decision and the metric

The question is not "which model is most accurate?" but "**how much of the inbox can we
automate while staying at least 97% right on what we automate?**" A support team cares
about three numbers per 10,000 messages: how many are handled automatically, how many of
those go to the wrong place (misroutes), and how many reach an agent. Raw accuracy hides
this trade-off. A 93%-accurate model that knows when it is unsure can automate most of the
inbox safely, while a more accurate model with poor confidence estimates might not.

So every classifier gets a confidence threshold chosen on validation to meet the target,
and policies are compared on coverage at that target. Fraud, lost cards, disputed payments,
refunds, formal complaints and vulnerable customers always go to a person, whatever the
confidence. The recommendation rule (the cheapest policy within 1 point of the best
coverage) was fixed before the test run.

## Results

Test set, the same 770 messages for every model (10 per intent); 95% bootstrap intervals.
Full tables: [`results/benchmark.md`](results/benchmark.md),
[`results/mcnemar.md`](results/mcnemar.md), [`results/escalation.md`](results/escalation.md).

<!-- results:benchmark -->
| Model | Accuracy [95% CI] | Macro-F1 | ECE | p95 latency | API-equiv. $ / 1k |
|---|---|---:|---:|---:|---:|
| `tfidf_lr` | 92.1 [90.1, 93.9] | 92.1 | 0.106 | 1 ms | 0.00 |
| `embed_lr` | 93.4 [91.7, 95.2] | 93.2 | 0.054 | 14 ms | 0.00 |
| `llm_zeroshot` | 87.1 [84.7, 89.5] | 86.7 | 0.110 | 3,124 ms | 0.32 |
| `llm_fewshot_knn` | 95.2 [93.6, 96.6] | 95.1 | 0.071 | 2,755 ms | 0.36 |
<!-- /results:benchmark -->

LLM latency is wall-clock time through the Claude Code CLI, including process start-up, so
an API deployment would be faster. Cost is the API-equivalent price per 1,000 messages.

![Selective prediction: accuracy on automated messages against coverage](results/figures/selective_prediction.png)

![Cost against accuracy](results/figures/cost_vs_accuracy.png)

**Reply drafting** ([`results/replies_eval.md`](results/replies_eval.md)):

<!-- results:replies -->
- Policy invention rate: **7.0% [3.4, 13.7]** of 100 validation replies had at least one unsupported policy claim.
- Claims supported by a cited article: 96.6% [94.7, 97.9].
- Said a colleague would follow up when the KB did not cover the question: 5 of 7.
- Judge–human agreement on 30 hand-labelled replies: **28 of 30** (93%), Cohen's kappa -0.03. Joshua flagged 1 and the judge flagged 1; with so few flags, kappa says little, so see the disagreements in the replies report.
<!-- /results:replies -->

**Complaints and vulnerability** ([`results/risk_eval.md`](results/risk_eval.md)):

<!-- results:risk -->
- CFPB complaint routing, product family accuracy on 498 test narratives: `tfidf_lr` 74.7%, `embed_lr` 72.5%, `llm_zeroshot` 73.7%.
- CFPB complaint routing, issue accuracy on 498 test narratives: `tfidf_lr` 50.6%, `embed_lr` 47.0%, `llm_zeroshot` 27.1%.
- Formal-complaint keyword rule: catches 5.7% [4.9, 6.6] of CFPB complaints and flags 0.0% [0.0, 0.4] of ordinary Banking77 messages.
- Vulnerability flag (LLM yes/no, complete labels): caught **41 of 41** vulnerable customers in the natural messages, recall 100.0% [91.4, 100.0], precision 50.6% [40.0, 61.2]. Chosen after seeing these labels, so optimistic.
<!-- /results:risk -->

## What I'd ship first, and what I wouldn't

1. **Shadow mode (4 to 6 weeks).** Run `embed_lr` and the escalation rules on live
   traffic without acting. Compare its intent and automate/escalate decision with what
   agents did. Re-fit the threshold on real messages: the test run showed a threshold fitted
   to just meet 97% on one sample lands slightly under it on another, so ship with a margin.
2. **Assist mode.** Show agents the predicted intent, the top 3 and the draft reply with
   citations. Agents send; nothing reaches a customer unreviewed. Measure handling time,
   edits to drafts and how often agents change the intent.
3. **Partial automation.** Automate routing (not replies) for the intents with the best
   shadow-mode accuracy, above the re-fitted threshold. Expand intent by intent.

What I would not ship yet: automatic replies to customers. The judge found unsupported
policy claims in 7% of drafts. Against my hand labels on 30 replies it agreed on 28 and
disagreed once in each direction, including one invented claim it missed. That is no sign
of leniency, but 30 replies with one flag each cannot show the judge is reliable; a larger
labelled sample would be needed before trusting it to gate replies on its own.

Guardrails: always-human intents, the vulnerability flag, the complaint flag, a confidence
threshold with a safety margin, citations required in every draft, a kill switch, and
weekly monitoring of coverage, misroutes and override rates.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| **Policy invention** in drafted replies | Drafts cite KB articles; a judge checks every claim; agents review every draft; unsupported claims are tracked as the headline safety metric. |
| **Vulnerable customers** handled by automation | Recall-first flag that forces a person: the LLM detector's yes/no (caught 41 of 41 labelled vulnerable customers, chosen on those labels). The free hosted demo cannot call the LLM, so it uses the keyword pre-filter only (38 of 41). See [docs/RISK.md](docs/RISK.md) for the FCA context. |
| **Drift** (new products, new phrasing, seasonal spikes) | Track coverage, confidence distribution and agent overrides weekly; re-fit the threshold; retrain from agent-corrected labels. |
| **Prompt injection** in customer messages | Messages are wrapped as data, prompts say never to follow instructions inside them, outputs are schema-constrained, and nothing is sent without an agent. The showcase includes an injection attempt. |
| **Cost spikes** | The default path costs nothing per message. LLM calls are gated by a projected-cost check and a budget cap; the LLM would be used only where it measurably helps. |

## What I'd do next

- **Fix the self-consistency bug and re-test the few-shot model.** A failed sample was counted
  as a disagreeing vote. Counted properly, self-consistency calibrates the few-shot classifier
  better than its stated confidence, so the few-shot escalation rows on test are for the
  weaker variant ([D21](docs/DECISIONS.md)). The recommended `embed_lr` policy is unaffected.
- **Fine-tune a small open model** on Banking77 and compare it with the LLM on cost per
  1,000 messages and accuracy.
- **Active learning from agent corrections**: route escalated messages to labelling and
  retrain on what agents changed.
- **Online A/B test** of assist mode. Randomise at customer level (so one customer never
  sees both arms). Primary metric: time to resolution. Guardrail metrics: re-contact rate
  within 7 days and complaint rate. Sample size:

<!-- results:ab -->
With illustrative assumptions (mean time to resolution 10 hours, standard deviation 15 hours, 5% minimum detectable change, alpha 0.05, power 80%, 1.3 contacts per customer with intra-customer correlation 0.3), the test needs about **11,846 customers (15,400 contacts) per arm**. Source: `results/ab_sample_size.json`.
<!-- /results:ab -->

## Reproducing this work

**Look.** The demo is live at
[triage-bench.streamlit.app](https://triage-bench.streamlit.app) (Streamlit Community
Cloud, entrypoint `app/streamlit_app.py`, dependencies from `uv.lock`, Python 3.12). It
runs locally with no API key: `uv run streamlit run app/streamlit_app.py`. The
`Dockerfile` also runs it on Hugging Face Spaces or any container host.

**Verify without a key.**

```bash
git clone <this repo> && cd triage-bench
uv sync
uv run triage-bench data fetch
uv run triage-bench verify
```

`verify` retrains the local models, replays every LLM response from the committed cache in
`results/llm_cache/`, recomputes every results file in a temporary directory, and prints
PASS or FAIL per file. It takes about 10 minutes on a laptop CPU, most of it embedding
Banking77 (the encoder is downloaded once, about 130 MB). The CFPB baselines need the CFPB
archive files, which the CFPB's site will not serve to scripts. Without them, `verify`
still replays and checks the complaint LLM results from the committed 500-row sample, and
marks the baseline files SKIP.

**Rerun live.** Copy `.env.example` to `.env` and add your own key (Anthropic, or any
OpenAI-compatible endpoint including local models), then run commands with
`--llm-mode live`. Every command that calls an LLM prints a projected cost first and needs
`--yes`. LLM outputs vary slightly between runs and models, so live numbers will be close
to these but not identical. That is why the cache is committed.

More detail: [docs/METHODS.md](docs/METHODS.md), [docs/DECISIONS.md](docs/DECISIONS.md),
[docs/RISK.md](docs/RISK.md).

## Data credits and licences

- **Banking77**: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence
  Encoders", PolyAI. CC BY 4.0. Loaded from Hugging Face (`PolyAI/banking77`).
- **CFPB Consumer Complaint Database** narratives (FOIA reading-room archive, May and June
  2026 exports): US public domain.
- **Encoder**: `BAAI/bge-small-en-v1.5`, MIT licence.
- Code: MIT ([LICENSE](LICENSE)).
