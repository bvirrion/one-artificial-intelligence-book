"""Exercise 2: the award in Moffatt v. Air Canada, from the fares the tribunal found."""
PAID = 1630.36                        # the two one-way tickets bought
BEREAVEMENT = 474.23 + 505.25         # the two trips at the bereavement fare, with charges and taxes
INTEREST, FEES = 36.14, 125.00        # pre-judgment interest and tribunal fees ordered

damages = PAID - BEREAVEMENT
total = damages + INTEREST + FEES
print(f"bereavement fares:  ${BEREAVEMENT:8.2f}")
print(f"damages:            ${damages:8.2f}  ({damages / PAID:.1%} of the price paid)")
print(f"total ordered:      ${total:8.2f}  (damages {damages / total:.1%} of it)")
