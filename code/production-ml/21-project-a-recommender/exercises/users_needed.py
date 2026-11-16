"""Exercise 3: how many test users the offline acceptance against ALS needs."""
import numpy as np
from lab.evalstats import items_for_power, paired_bootstrap
from moviekit import upto

s = upto("s05_offline", "for other in")
sys_, als = s.metrics["system"][0], s.metrics["ALS"][0]
d = sys_ - als
need = items_for_power(d.std(ddof=1), d.mean())
print(f"gain {d.mean():.4f}, sd of the per-user difference {d.std(ddof=1):.4f}: "
      f"{need} users for power 0.8")
rng = np.random.default_rng(0)
for n in (100, 200, 400, 610):
    passed = 0
    for _ in range(100):
        pick = rng.choice(s.n_users, n, replace=True)
        passed += paired_bootstrap(sys_[pick], als[pick], n=1_000, seed=1).low > 0
    print(f"{n:4d} users: the test passes in {passed} of 100 resamples")
