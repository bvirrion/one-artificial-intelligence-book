"""A support assistant as a product, and its customers (chapter 26)."""
import numpy as np
from lab import expsim
from product import LAUNCH, per_user, ratio, simulate, solve_rates

old = solve_rates()
conv, people = simulate(old, old)  # every customer on the old version
weeks = range(LAUNCH - 4, LAUNCH)  # four weeks, as the test will run
ups, rated = per_user(conv, "ups", weeks), per_user(conv, "rated", weeks)
users = np.flatnonzero(rated > 0)
ups, rated = ups[users], rated[users]
print(f"{users.size} users rated {rated.sum():.0f} replies; thumbs up "
      f"{ups.sum() / rated.sum():.3f}; ratings per user: median "
      f"{np.median(rated):.0f}, 99th percentile {np.quantile(rated, 0.99):.0f}")
naive_hits = delta_hits = 0
for k in range(200):  # 200 A/A tests: both arms on the same version
    arm = expsim.assign(users, f"aa-{k}")
    r = ratio(ups, rated, arm)
    p, n = [ups[arm == a].sum() / rated[arm == a].sum() for a in (0, 1)], [
        rated[arm == a].sum() for a in (0, 1)]
    naive = np.sqrt(sum(q * (1 - q) / m for q, m in zip(p, n, strict=True)))
    naive_hits += abs(r.estimate) > 1.96 * naive
    delta_hits += abs(r.estimate) > 1.96 * r.se
print(f"A/A tests called significant at 5 %, of 200: replies as independent "
      f"{naive_hits}, users as independent (delta method) {delta_hits}")
print(f"last split: standard error {naive:.4f} by replies, {r.se:.4f} by the delta "
      f"method ({r.se / naive:.2f} times)")
