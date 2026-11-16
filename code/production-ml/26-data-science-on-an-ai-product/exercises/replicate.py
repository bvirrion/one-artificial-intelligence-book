"""Exercise 8: a second test of the new version on shoppers only, with new customers
(another seed) and another assignment salt: does the shoppers' gain hold?"""
from kit import expsim, run_test

for name, kw in (("first test", {}),
                 ("second test", dict(salt="assistant-v2-shoppers", seed=1))):
    s, a, seller, _, _ = run_test(**kw)
    m = seller == 0
    r = expsim.difference(s["solved"][m], a[m])
    print(f"{name}: shoppers {m.sum()}, problems solved per user {r.estimate:+.3f} "
          f"[{r.low:+.3f}, {r.high:+.3f}], p {r.p:.3f}")
