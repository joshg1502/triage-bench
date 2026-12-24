# Error analysis: `embed_lr` on val (full val set, all models (1001 messages))

The 15 most frequent (gold → predicted) confusions out of 1001 messages.

## 1. `transfer_not_received_by_recipient` → `balance_not_updated_after_bank_transfer` (3)

- "I transferred money and it didn't get there."
- "Why hasn't my son received the transfer I sent to him earlier?"
- "I completed a transfer within the UK two days ago, but it is still not showing received.  I have verified the account number is correct already.  Is there anything else I need to do or is there a problem?"

## 2. `transfer_not_received_by_recipient` → `pending_transfer` (3)

- "I am worried that too much time has gone by for a transfer to be completed."
- "Still waiting for transfer to be completed."
- "How long should it take for a transfer to go through? I have been waiting a while."

## 3. `balance_not_updated_after_bank_transfer` → `pending_transfer` (2)

- "How long does it take for a transfer to post"
- "My transfer is pending too long."

## 4. `balance_not_updated_after_bank_transfer` → `transfer_not_received_by_recipient` (2)

- "Money that I have transferred hasn't arrived yet"
- "I transferred some money a couple days ago but haven't received it yet. How long should I expect to wait?"

## 5. `card_arrival` → `card_delivery_estimate` (2)

- "Should I keep waiting for my card to be delivered?"
- "maximum how many days get the courier?"

## 6. `declined_transfer` → `failed_transfer` (2)

- "How do I make my transfer go through"
- "How can I find a way to transfer money without it being rejected?"

## 7. `failed_transfer` → `beneficiary_not_allowed` (2)

- "Why was my transaction not approved?"
- "Hi I'm sending some money over to an investment bank I do business and the transaction is being rejected. I'm not sure why as I think I have the right details."

## 8. `pending_top_up` → `top_up_failed` (2)

- "Is there a problem with the top up system? My transaction hasn't gone through properly"
- "I added money to the card but the transaction didn't go through"

## 9. `activate_my_card` → `card_not_working` (1)

- "I just got my card and cannot get it to work."

## 10. `apple_pay_or_google_pay` → `top_up_by_cash_or_cheque` (1)

- "What services can I use to top up?"

## 11. `automatic_top_up` → `card_delivery_estimate` (1)

- "How do I get refills to my card when I'm traveling?"

## 12. `automatic_top_up` → `topping_up_by_card` (1)

- "How do I access the option to top up?"

## 13. `automatic_top_up` → `transfer_into_account` (1)

- "Can I have money transferred into my account at different intervals along my trip?"

## 14. `balance_not_updated_after_bank_transfer` → `reverted_card_payment?` (1)

- "I can still see money in my account after making a payment"

## 15. `balance_not_updated_after_cheque_or_cash_deposit` → `verify_source_of_funds` (1)

- "Where is the money I put in the bank?"
