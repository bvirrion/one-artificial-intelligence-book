"""Weekend problem: buy, label or synthesise 200,000 preference pairs. Every input is invented."""
from common import step

s = step("s05_quality.py")
PAIRS = 200_000
HOURLY = 40.0
in_house_item = s["cost"](1, 3, HOURLY)[1]          # three raters, gold and review
in_house_right = s["majority_right"](3, 0.80)
single_item = s["cost"](1, 1, HOURLY)[1]            # one rating, for audits
AUDIT = 2_000                                       # pairs re-labelled in-house, three raters

VENDOR_PRICE = (2.50, 6.00)                         # per pair
VENDOR_USABLE = 0.92                                # share passing our audit
SYNTH_COST = 0.01                                   # compute per generated pair
SYNTH_USABLE = 0.70                                 # judge agrees with our audited label

print(f"in house: ${in_house_item:.2f} a pair, right {in_house_right:.3f}, "
      f"${in_house_item / in_house_right:.2f} a usable pair, ${in_house_item * PAIRS:,.0f} in all")
audit = AUDIT * in_house_item
print(f"audit of {AUDIT:,} pairs in house: ${audit:,.0f}")
for price in VENDOR_PRICE:
    total = price * PAIRS + audit
    print(f"vendor at ${price:.2f}: ${total:,.0f} with audit; ${total / (PAIRS * VENDOR_USABLE):.2f} a usable"
          " pair")
total = SYNTH_COST * PAIRS + audit
print(f"synthetic: ${total:,.0f} with audit; ${total / (PAIRS * SYNTH_USABLE):.3f} a usable pair; "
      f"audit is {audit / total:.0%} of it")
for usable in (0.5, 0.7, 0.9):
    print(f"synthetic at {usable:.0%} usable: ${total / (PAIRS * usable):.3f} a usable pair, "
          f"{PAIRS * usable:,.0f} usable pairs")
needed = PAIRS / SYNTH_USABLE
print(f"pairs to generate for 200,000 usable at 70%: {needed:,.0f}; cost ${SYNTH_COST * needed + audit:,.0f}")
breakeven = (in_house_item / in_house_right * PAIRS * VENDOR_USABLE - audit) / PAIRS
print(f"vendor price at which buying costs the same per usable pair as in house: ${breakeven:.2f}")
print(f"audit precision: a 2,000-pair audit measures 70% within +/- {1.96 * (0.7 * 0.3 / AUDIT) ** 0.5:.1%}")
print(f"one rating, for a spot check: ${single_item:.2f} a pair")
