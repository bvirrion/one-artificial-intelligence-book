"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, USERS, WEEKS, per_user, ratio, simulate, solve_rates

old, new = solve_rates(), solve_rates(turns=3)
arm = expsim.assign(np.arange(USERS), "assistant-v2")
conv, people = simulate(old, new, arm=arm)
who = np.flatnonzero(people["eligible"])
a = arm[who]
print("new - old, week by week [95 % interval]")
print("week   thumbs up per rated reply      share of conversations solved")
for w in range(LAUNCH, WEEKS):
    s = {k: per_user(conv, k, [w])[who] for k in ("ups", "rated", "solved")}
    n = per_user(conv, None, [w])[who]
    t = ratio(s["ups"], s["rated"], a)
    v = ratio(s["solved"], n, a)
    print(f"{w - LAUNCH + 1:4d}   {t.estimate:+.3f} [{t.low:+.3f}, {t.high:+.3f}]"
          f"       {v.estimate:+.3f} [{v.low:+.3f}, {v.high:+.3f}]")
first = conv["new"] & (conv["week"] >= LAUNCH)
k = np.zeros(USERS, int)
nth = np.empty(first.sum(), int)
for i, u in enumerate(conv["user"][first]):  # how many new-version conversations before
    nth[i], k[u] = k[u], k[u] + 1
ups, rated = conv["ups"][first], conv["rated"][first]
print("new version only: thumbs up per rated reply, by conversations already had "
      "with it")
for name, lo, hi in (("none", 0, 1), ("1", 1, 2), ("2-3", 2, 4), ("4-7", 4, 8),
                     ("8 or more", 8, 999)):
    m = (nth >= lo) & (nth < hi)
    print(f"  {name:9s} {ups[m].sum() / rated[m].sum():.3f} ({m.sum()} conversations)")
