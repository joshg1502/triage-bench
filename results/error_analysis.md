# Error analysis: `embed_lr` on test (full test set)

The 15 most frequent (gold → predicted) confusions out of 3080 messages.

## 1. `pending_transfer` → `transfer_timing` (5)

- "How long can an EU transfer take?"
- "How long do transfer pend for?"
- "When will the transfer go through?"

## 2. `beneficiary_not_allowed` → `failed_transfer` (4)

- "I've tried numerous times to submit a transfer of funds. Why isn't it going through?"
- "I tried to transfer money but it said it wasn't possible? I've done this before and it worked why isn't it working now?"
- "I have tried transferring money numerous times.  All I keep getting is an error message.  Can you tell me what is going on and how this van be fixed?"

## 3. `declined_transfer` → `beneficiary_not_allowed` (4)

- "How do I contact customer support about a transfer?"
- "Why was I unable to do a transfer?"
- "Trouble transferring transaction contact for help"

## 4. `fiat_currency_support` → `exchange_via_app` (4)

- "How do I change currencies to euros?"
- "Am I able to exchange currencies?"
- "Can I exchange currencies?"

## 5. `top_up_reverted` → `top_up_failed` (4)

- "The app wouldn't accept my top up."
- "I believe my money did not go through with my top up, was there a problem on your end?"
- "I put money into my account for the minimum balance but the application didn't accept."

## 6. `balance_not_updated_after_bank_transfer` → `transfer_not_received_by_recipient` (3)

- "I made an out of country transfer and it hasn't went through yet."
- "I transferred some money but it is yet to arrive."
- "Where is my money? I transfered it and it isn't in my account."

## 7. `balance_not_updated_after_bank_transfer` → `transfer_timing` (3)

- "How long does it take for an international transfer into my account?"
- "When will my transfer be available in my account."
- "How long until my transfer will be available to me"

## 8. `card_delivery_estimate` → `card_arrival` (3)

- "my card was not in the mail again can you advise?"
- "When can I expect to receive my new card?"
- "I am waiting for my card to arrive."

## 9. `disposable_card_limits` → `get_disposable_virtual_card` (3)

- "Do these virtual cards have any caps on using them?"
- "Are there any hindrances to using a disposable virtual card?"
- "What can I use a virtual disposable card for?"

## 10. `failed_transfer` → `beneficiary_not_allowed` (3)

- "I transferred my funds, why did it not go through?"
- "My transfer will not go through."
- "What is stopping my money from transferring?"

## 11. `pending_top_up` → `topping_up_by_card` (3)

- "So I just put my top-up into the card and it hasn't changed."
- "OMG!  I'm trying to load my card and it wont top up!  I desperately need the money either on my card or in my bank, where is it?"
- "Where is the money I topped off with?"

## 12. `pending_transfer` → `balance_not_updated_after_bank_transfer` (3)

- "Why is my transfer not done yet?"
- "I transferred money yesterday, but it still isn't available?"
- "Why is a money transfer not showing?"

## 13. `pending_transfer` → `transfer_not_received_by_recipient` (3)

- "Why hasn't my transfer gone through yet?"
- "When will the transfer be completed?"
- "Someone transferred money to me and it doesn't show"

## 14. `supported_cards_and_currencies` → `getting_spare_card` (3)

- "I have 1 other US card.  Can you take that?"
- "If I only have 1 other US card, can you take it?"
- "Will you accept my other card?"

## 15. `wrong_amount_of_cash_received` → `declined_cash_withdrawal` (3)

- "Why did I not get my cash back after I withdrew?"
- "My cash withdrawal was partly declined"
- "Will declined funds I tried to withdraw be returned to me?"
