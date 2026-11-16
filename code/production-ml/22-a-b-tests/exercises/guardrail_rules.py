"""Exercise 6: two rules for the refunds guardrail, on three pages, 200 tests each."""
import numpy as np
from abkit import N, outcomes, pick, salts
from lab import expsim
from lab.evalstats import items_for_power

PAGES = {"inert page": expsim.Effect(),
         "lighter page": expsim.Effect(conversion=0.05, latency_ms=-20),
         "regretted page": expsim.Effect(conversion=0.05, refund=0.01)}
arms = salts("guard", 200)
for name, effect in PAGES.items():
    both = outcomes(effect)
    true = both[1]["refunds"].mean() / both[0]["refunds"].mean() - 1
    res = [expsim.difference(pick(both, a, "refunds"), a, relative=True) for a in arms]
    exclude = np.mean([r.high >= 0.10 for r in res])  # cannot exclude a harm above 10 %
    signif = np.mean([r.low > 0 for r in res])  # a significant harm at 0.05
    print(f"{name:14s} true refunds {true:+.3f}: blocked by 'exclude a harm above 10 %'"
          f" {exclude:.3f}, by 'no significant harm' {signif:.3f}")
refunds = outcomes(expsim.Effect())[0]["refunds"]
for margin in (0.05, 0.03):  # the distance from the true harm, 5 %, to the allowance
    need = items_for_power(np.sqrt(2) * refunds.std(ddof=1), margin * refunds.mean())
    print(f"to exclude 10 % with power 0.8 when the truth is {0.10 - margin:+.2f}: "
          f"{need:,} users an arm ({N // 2:,} in this test)")
