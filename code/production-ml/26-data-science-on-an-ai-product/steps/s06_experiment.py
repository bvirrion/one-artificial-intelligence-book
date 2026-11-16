"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, USERS, WEEKS, per_user, ratio, simulate, solve_rates

old, new = solve_rates(), solve_rates(turns=3)
arm = expsim.assign(np.arange(USERS), "assistant-v2")  # by user, half each
conv, people = simulate(old, new, arm=arm)
test = range(LAUNCH, WEEKS)  # four weeks
who = np.flatnonzero(people["eligible"])  # customers when the test started, or after
a = arm[who]
chi2, p = expsim.srm(a)
print(f"{who.size} users in the test: {np.sum(a == 0)} old, {np.sum(a == 1)} new; "
      f"sample-ratio p = {p:.2f}")
s = {k: per_user(conv, k, test)[who] for k in ("ups", "rated", "messages", "solved")}
s["conversations"] = per_user(conv, None, test)[who]
print(f"  {'metric':31s} {'old':>7s} {'new':>7s}  new - old [95 % interval]")


def show(name, r):
    print(f"  {name:31s} {r.control:7.3f} {r.treatment:7.3f}  {r.estimate:+.3f} "
          f"[{r.low:+.3f}, {r.high:+.3f}]")


show("thumbs up per rated reply", ratio(s["ups"], s["rated"], a))
show("messages per conversation", ratio(s["messages"], s["conversations"], a))
show("share of conversations solved", ratio(s["solved"], s["conversations"], a))
show("conversations per user", expsim.difference(s["conversations"], a))
show("problems solved per user", expsim.difference(s["solved"], a))
