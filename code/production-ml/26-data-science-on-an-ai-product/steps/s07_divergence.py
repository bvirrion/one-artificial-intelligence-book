"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, USERS, WEEKS, per_user, ratio, simulate, solve_rates

old, new = solve_rates(), solve_rates(turns=3)
arm = expsim.assign(np.arange(USERS), "assistant-v2")
test = range(LAUNCH, WEEKS)


def effects(conv, people):
    who = np.flatnonzero(people["eligible"])
    s = {k: per_user(conv, k, test)[who] for k in ("ups", "rated", "solved")}
    n, a = per_user(conv, None, test)[who], arm[who]
    return (ratio(s["ups"], s["rated"], a).estimate,
            ratio(s["solved"], n, a).estimate,
            expsim.difference(s["solved"], a).estimate)


print("the same test, replayed with one cause at a time (new - old)")
print(f"  {'what changes':40s} thumbs up  solved share  solved per user")
for name, kw in (("everything (the test)", {}),
                 ("only the solve rates", dict(tone=0, calm=0, like=0)),
                 ("only the warm tone: thumbs", dict(calm=0, like=0)),
                 ("only the tone: giving up after it", dict(tone=0, like=0)),
                 ("only the tone: coming back", dict(tone=0, calm=0))):
    rates = new if name.startswith(("every", "only the solve")) else old
    t, s, u = effects(*simulate(old, rates, arm=arm, **kw))
    print(f"  {name:40s} {t:+9.3f} {s:+13.3f} {u:+16.3f}")
