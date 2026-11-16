"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, USERS, WEEKS, per_user, ratio, simulate, solve_rates

RULE = {  # written before the test started
    "goal": "problems solved per user: ship if its interval is above zero",
    "guardrail": "share of conversations solved: its interval must stay above -0.01",
    "validity": "sample-ratio p above 0.001; four full weeks",
    "not used": "thumbs up, shown for information"}
old, new = solve_rates(), solve_rates(turns=3)
arm = expsim.assign(np.arange(USERS), "assistant-v2")
conv, people = simulate(old, new, arm=arm)
test = range(LAUNCH, WEEKS)
who = np.flatnonzero(people["eligible"])
s = {k: per_user(conv, k, test)[who] for k in ("ups", "rated", "solved")}
n, a = per_user(conv, None, test)[who], arm[who]
goal = expsim.difference(s["solved"], a)
guard = ratio(s["solved"], n, a)
srm_p = expsim.srm(a)[1]
checks = {"goal": goal.low > 0, "guardrail": guard.low > -0.01,
          "validity": srm_p > 0.001}
for key, rule in RULE.items():
    print(f"{key:9s} {rule}")
print(f"goal      {goal.estimate:+.3f} [{goal.low:+.3f}, {goal.high:+.3f}]: "
      f"{'met' if checks['goal'] else 'not met'}")
print(f"guardrail {guard.estimate:+.3f} [{guard.low:+.3f}, {guard.high:+.3f}]: "
      f"{'held' if checks['guardrail'] else 'broken'}")
print(f"validity  sample-ratio p = {srm_p:.2f}: "
      f"{'ok' if checks['validity'] else 'failed'}")
thumbs = ratio(s["ups"], s["rated"], a)
print(f"decision: {'ship' if all(checks.values()) else 'do not ship'} "
      f"(thumbs up {thumbs.estimate:+.3f} [{thumbs.low:+.3f}, {thumbs.high:+.3f}], "
      "not part of the rule)")
