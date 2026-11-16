"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, USERS, WEEKS, per_user, ratio, simulate, solve_rates

old, new = solve_rates(), solve_rates(turns=3)
arm = expsim.assign(np.arange(USERS), "assistant-v2")
conv, people = simulate(old, new, arm=arm)
test = range(LAUNCH, WEEKS)
who = np.flatnonzero(people["eligible"])
s = {k: per_user(conv, k, test)[who] for k in ("ups", "rated", "solved")}
n, a, seller = per_user(conv, None, test)[who], arm[who], people["seller"][who]
print("new - old by segment, known at sign-up [95 % interval]")
for name, m in (("shoppers", seller == 0), ("sellers", seller == 1)):
    t = ratio(s["ups"][m], s["rated"][m], a[m])
    v = ratio(s["solved"][m], n[m], a[m])
    c = expsim.difference(n[m], a[m])
    u = expsim.difference(s["solved"][m], a[m])
    print(f"{name} ({m.sum()} users)")
    for label, r in (("thumbs up per rated reply", t), ("share solved", v),
                     ("conversations per user", c), ("problems solved per user", u)):
        print(f"  {label:26s} {r.control:6.3f} -> {r.treatment:6.3f}  "
              f"{r.estimate:+.3f} [{r.low:+.3f}, {r.high:+.3f}]")
