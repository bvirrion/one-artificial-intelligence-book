"""Exercise 4: A/A tests on the old version, thumbs up per rated reply, over windows of
1, 2, 4 and 8 weeks: how often replies-as-independent and the delta method call a
difference that is not there."""
import numpy as np
from kit import OLD, expsim, product

conv, _ = product.simulate(OLD, OLD)
for n_weeks in (1, 2, 4, 8):
    weeks = range(product.LAUNCH - n_weeks, product.LAUNCH)
    ups, rated = (product.per_user(conv, k, weeks) for k in ("ups", "rated"))
    users = np.flatnonzero(rated > 0)
    ups, rated = ups[users], rated[users]
    naive_hits = delta_hits = 0
    for k in range(200):
        arm = expsim.assign(users, f"aa-{k}")
        r = product.ratio(ups, rated, arm)
        p = [ups[arm == a].sum() / rated[arm == a].sum() for a in (0, 1)]
        n = [rated[arm == a].sum() for a in (0, 1)]
        naive = np.sqrt(sum(q * (1 - q) / m for q, m in zip(p, n, strict=True)))
        naive_hits += abs(r.estimate) > 1.96 * naive
        delta_hits += abs(r.estimate) > 1.96 * r.se
    print(f"{n_weeks} weeks: {rated.mean():.2f} ratings per rating user; false alarms "
          f"of 200: replies {naive_hits}, delta method {delta_hits}; standard errors "
          f"{naive:.4f} and {r.se:.4f}")
