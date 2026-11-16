"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from product import LAUNCH, simulate, solve_rates

old = solve_rates()
conv, people = simulate(old, old)  # every customer on the old version
print("week  active  conversations  messages  solved  thumbs up   sign-ups")
print("      users   per user       per conv. share   per rating")
signups = np.bincount(people["signup"], minlength=LAUNCH)
for w in range(LAUNCH):
    m = conv["week"] == w
    active = np.unique(conv["user"][m]).size
    thumbs = conv["ups"][m].sum() / conv["rated"][m].sum()
    msgs, solved = conv["messages"][m].mean(), conv["solved"][m].mean()
    print(f"{w:4d} {active:7d} {m.sum() / active:10.2f} {msgs:12.2f} {solved:8.3f}"
          f" {thumbs:8.3f} {signups[w]:10d}")
