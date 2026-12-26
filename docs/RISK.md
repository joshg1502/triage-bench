# Risk: why some messages always go to a person

This is a plain-language summary of the UK rules that shape the escalation design. It is
not legal advice. Northbank is fictional; the rules below apply to real UK firms.

## Consumer Duty

The FCA's [Consumer Duty](https://www.fca.org.uk/firms/consumer-duty) (Principle 12 and
the rules in [PRIN 2A](https://www.handbook.fca.org.uk/handbook/PRIN/2A/)) has applied to
open products since 31 July 2023 and to closed products since 31 July 2024. It requires
firms to deliver good outcomes for retail customers, including through customer support
that meets their needs and does not create unreasonable barriers. Firms must monitor the
outcomes different groups of customers get, including customers with characteristics of
vulnerability.

For this project, that means automation is judged by outcomes, not only by accuracy: a
wrong automated reply to a customer in difficulty is a worse failure than a slower reply to
someone else.

## Vulnerable customers (FG21/1)

The FCA's [guidance on the fair treatment of vulnerable customers
(FG21/1)](https://www.fca.org.uk/publications/finalised-guidance/guidance-firms-fair-treatment-vulnerable-customers)
describes a vulnerable customer as someone who, because of their personal circumstances,
is especially susceptible to harm, particularly when a firm is not acting with appropriate
care. It groups the drivers into four areas: **health**, **life events** (such as
bereavement or job loss), **resilience** (such as low income or debt) and **capability**
(such as low literacy, digital or language skills). It expects firms to understand their
customers' needs, equip staff to respond, and take vulnerability into account in customer
service and communications. See also the FCA's page on [treating vulnerable consumers
fairly](https://www.fca.org.uk/firms/treating-vulnerable-consumers-fairly).

The vulnerability flag's categories map onto these drivers: `health`;
`bereavement` (life events); `financial_difficulty` (resilience); `capability_language`
(capability); and `coercion_scam`, because people being scammed or controlled by someone
else are at acute risk of harm.

## Formal complaints

Complaints handling rules are in the FCA Handbook,
[DISP 1](https://www.handbook.fca.org.uk/handbook/DISP/1/). The FCA's definition of a
[complaint](https://www.handbook.fca.org.uk/handbook/glossary/G156.html) is broad: any oral
or written expression of dissatisfaction, whether justified or not, alleging that the
customer has suffered (or may suffer) loss, distress or inconvenience. Complaints have
deadlines and must be handled by people who can investigate them.

The keyword rule in this project only catches customers who say they are complaining. That
is a floor, not a definition: many dissatisfied messages are complaints under the FCA's
wording. `results/risk_eval.md` measures how much the keyword rule misses.

## What the system does

- **Vulnerability signal → always a person.** The LLM detector's yes/no raises it; on the
  labelled set it caught all 41 vulnerable customers in the natural messages, though it was
  chosen on those labels (see `results/risk_eval.md`). The free hosted demo cannot call the
  LLM, so there the keyword pre-filter raises it instead (38 of 41). Recall is the headline
  metric, because a missed vulnerable customer costs far more than an unnecessary handover.
- **Formal complaint → always a person.**
- **Always-human intents** (`config/always_human_intents.yaml`): fraud, lost or stolen cards
  and phones, payments the customer does not recognise, double charges and refund requests.
- **Below the confidence threshold → a person.**
- Draft replies are suggestions for an agent. Nothing here sends a message to a customer.

## Known limits

- The vulnerability evaluation set is small (300 messages) and labelled by one person, and
  one third of it is synthetic. Treat its numbers as indicative.
- Banking77 and CFPB narratives are not UK customer messages. CFPB narratives are written to
  a US regulator, which makes them longer and more formal than chat messages.
- The detector sees one message. Vulnerability often shows over a conversation or in account
  behaviour, which this project does not model.
