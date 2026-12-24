# Risk evaluation

Complaint routing, the formal-complaint flag and the vulnerable-customer flag. See docs/RISK.md for why these flags override automation.

## Complaint routing (CFPB narratives)

**Pending data.** The CFPB sample is not present. See `triage-bench data fetch --cfpb`.

## Formal-complaint flag

A keyword rule (for example "formal complaint", "ombudsman", "I want to complain") that forces escalation.

- Flag rate on Banking77 validation messages (ordinary support queries): 0.0% [0.0, 0.4] (0/1001).
- Recall on CFPB test narratives (every one is a complaint to a regulator): pending the CFPB sample.

CFPB narratives are complaints by construction but rarely use the word, so low recall there means the keyword rule catches only customers who say they are complaining. In a UK firm, any expression of dissatisfaction can count as a complaint (see docs/RISK.md), so this rule is a floor, not a complaint detector.

## Vulnerable-customer flag

**Pending.** The candidate pool has not been built yet (it needs the CFPB sample). Run `triage-bench risk pool --yes`.
