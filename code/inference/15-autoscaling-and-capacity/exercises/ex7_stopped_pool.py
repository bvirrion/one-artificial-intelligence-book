"""Exercise 7: a warm pool of stopped workers, paid a share of a running one, against headroom."""
import numpy as np
from _sim import minutes

ns = minutes()
SLOW, TARGET = ns["SLOW"], ns["TARGET"]


def plan(rate, headroom, warm, share):
    above, hours = ns["score"](rate, ns["serving"](ns["seasonal"](rate, headroom, SLOW), SLOW, warm), range(7, 14))
    return above, hours + share * warm * 24 * 7


print("pool cost  headroom  warm  worker-hours a week (past)  fresh: mean above  worst")
for share in (1.0, 0.25, 0.1, 0.0):
    options = [(h, w) for h in np.round(np.arange(0.0, 1.01, 0.05), 2) for w in range(0, 41, 4)]
    meets = [o for o in options if all(plan(r, *o, share)[0] <= TARGET for r in ns["past"])]
    h, w = min(meets, key=lambda o: np.mean([plan(r, *o, share)[1] for r in ns["past"]]))
    hours = np.mean([plan(r, h, w, share)[1] for r in ns["past"]])
    fresh = [plan(r, h, w, share)[0] for r in ns["fresh"]]
    print(f"{share:9.0%} {h:9.0%} {w:5} {hours:27.0f} {np.mean(fresh):18.2%} {max(fresh):6.2%}")
