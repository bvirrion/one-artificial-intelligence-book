"""Exercise 7: what Llama 2's 1,418,091 Meta comparisons would cost at this chapter's invented
inputs, one rating each, at two and at five minutes a comparison."""
from common import step

s = step("s04_labels.py")
N = 1_418_091  # Llama 2 paper, Table 6
for minutes in (2.0, 5.0):
    for hourly in s["HOURLY"]:
        hours, total = s["cost"](N, 1, hourly, minutes=minutes)
        print(f"{minutes:.0f} min, ${hourly:.0f}/h: {hours:,.0f} rater-hours, ${total / 1e6:.2f}M")
