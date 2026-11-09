"""The words that move the score most, in each direction."""
import math

from s05_numbers import setup

model, test_messages, test_labels = setup()
log_odds = {w: math.log(model["prob"]["spam"][w] / model["prob"]["ham"][w]) for w in model["vocab"]}
ranked = sorted(log_odds, key=log_odds.get)
print("towards spam:    ", ", ".join(f"{w} {log_odds[w]:+.1f}" for w in ranked[::-1][:6]))
print("towards not spam:", ", ".join(f"{w} {log_odds[w]:+.1f}" for w in ranked[:6]))
