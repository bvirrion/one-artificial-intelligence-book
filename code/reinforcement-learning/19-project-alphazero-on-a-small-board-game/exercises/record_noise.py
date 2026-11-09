"""Exercise 1: how much a record of 40 games should vary if the games were independent, against what one seed's
evaluations showed (s06's log: 14, 33, 30, 33, 12, 30, 15 and 28 losses at iterations 5 to 40)."""
from math import comb, sqrt

losses = [14, 33, 30, 33, 12, 30, 15, 28]
p = sum(losses[-4:]) / (4 * 40)  # the loss rate over the last four evaluations
sd = sqrt(40 * p * (1 - p))
print(f"loss rate {p:.3f}; independent games: standard deviation {sd:.1f} losses in 40")
tail = sum(comb(40, k) * p**k * (1 - p) ** (40 - k) for k in range(31, 41))
print(f"chance of more than 30 losses: {tail:.3f}; of at most 15: "
      f"{sum(comb(40, k) * p**k * (1 - p) ** (40 - k) for k in range(16)):.4f}")
print(f"the evaluations' own spread: from {min(losses)} to {max(losses)}, standard deviation "
      f"{sqrt(sum((x - sum(losses) / 8) ** 2 for x in losses) / 7):.1f}")
