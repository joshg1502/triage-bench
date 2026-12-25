# Reply drafting evaluation

100 replies drafted for a fixed random sample of validation messages with `claude_code/haiku` (templates `reply-v1`, `judge-v1`). The predicted intent comes from `embed_lr`, and the top 3 Northbank KB articles are retrieved by embedding similarity. An LLM judge with a fixed rubric checks each factual claim against the articles the reply cited. 95% Wilson intervals.

| Metric | Value |
|---|---|
| **Policy invention rate** (replies with any unsupported policy claim) | **7.0% [3.4, 13.7] (7 of 100)** |
| Replies with every claim supported | 85.0% [76.7, 90.7] (85 of 100) |
| Claims supported (claim level) | 96.6% [94.7, 97.9] (486 of 503) |
| Replies citing an article that was not retrieved | 0.0% [0.0, 3.7] (0 of 100) |
| Says a colleague will follow up, when the KB does not cover the true intent | 71.4% [35.9, 91.8] (5 of 7) |
| Says a colleague will follow up, when the KB covers the true intent | 39.8% [30.4, 49.9] (37 of 93) |
| Errors | 0 |
| API-equivalent cost per 1,000 replies (draft + judge) | $1.22 |

## Human agreement with the judge

On 30 hand-labelled replies, the judge and Joshua agree on policy invention 93% of the time (Cohen's kappa -0.03). Joshua flagged 3% of them; the judge flagged 3%.

## Caveats

- The judge is the same model family as the drafter, which can make it lenient. The human agreement check above exists to measure this.
- Saying a colleague will follow up is also required for always-human topics (fraud, lost cards), so deferral on covered intents is not by itself a failure.

## Replies flagged for policy invention

**train-3038** (getting_virtual_card): What is the best way to get my virtual card?

> The quickest way to get a virtual card is in the app. Go to **Cards > New virtual card**. It is ready to use straight away for online payments and in mobile wallets [NB-021]. Standard plan customers can have up to 3 virtual cards at once, free of charge [NB-021]. Virtual cards can't be used for cash withdrawals or for payments that need a physical card [NB-021].

Unsupported: The quickest way to get a virtual card is in the app.

**train-666** (extra_charge_on_statement): There is a 1£ charge that appears as pending on my statement. What is that? I haven't purchased anything for a pound there.

> Thanks for getting in touch, and I'm sorry this has worried you. Northbank does not charge a fee on card payments in pounds [NB-004], so this is not a Northbank fee. Merchants can use a trading name that differs from their shop name, so please check the merchant name in the app first [NB-010]. If you still don't recognise the payment, freeze your card straight away and use Report a problem under the payment [NB-010]. If you recently added a new card to top up, we may have placed a small temporary charge with a code, which is released within 5 working days [NB-014]. I've passed your message on. A colleague will follow up soon.

Unsupported: The charge the customer is asking about is not a Northbank fee.

**train-6769** (reverted_card_payment?): I just checked and my payment was cancelled, why?

> Hello, thanks for getting in touch. When a card payment shows as cancelled, it usually means the merchant did not complete the payment. The reserved money is released and returns to your available balance. This is normal and needs no action from you [NB-008]. Our information doesn't say why a particular merchant didn't complete a payment, so the merchant is the best place to ask. If you have any other concerns, please let us know.

Unsupported: The merchant is the best place to ask about why a payment was not completed.

**train-7525** (failed_transfer): I couldn't make a transfer

> Sorry to hear your transfer didn't go through. A transfer can fail or be declined if the recipient's details are wrong, the recipient's bank rejects it, or it breaks our security rules. Failed transfers are returned to your account, usually within 3 working days [NB-017]. You can check the status and the recipient's details in the app [NB-017]. If the transfer is still pending, you can cancel it there [NB-017]. Could you tell us what you saw when it didn't work?

Unsupported: If the transfer is still pending, you can cancel it there (in the app).

**train-8786** (cash_withdrawal_not_recognised): I saw on the app that a cash withdrawal was completed on my account; however, I did not complete it.

> Thank you for letting us know, and I'm sorry to hear about a withdrawal you didn't make. I don't have the information I need to look into this one, so I've passed your message on. A colleague will follow up soon.

Unsupported: A colleague will follow up soon.
