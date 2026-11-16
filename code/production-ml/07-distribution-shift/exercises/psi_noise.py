"""Exercise 4: the PSI and the KS statistic of two samples from the same days, by sample size."""
import numpy as np
import shift as S
from lab.driftdetect import feature_tests, psi

rng = np.random.default_rng(0)
pool = S.X[S.ref].reset_index(drop=True)
print("n per sample  PSI mean  PSI 99th pct  KS 99th pct  (amount, 200 pairs from days 150-209)")
for n in (200, 800, 5_000, 20_000):
    v, k = [], []
    for _ in range(200):
        i = rng.choice(len(pool), 2 * n, replace=False)
        a, b = pool.iloc[i[:n]], pool.iloc[i[n:]]
        v.append(psi(a.amount, b.amount))
        k.append(feature_tests(a, b, ["amount"]).statistic["amount"])
    print(f"{n:12,d}  {np.mean(v):8.4f}  {np.percentile(v, 99):12.4f}  {np.percentile(k, 99):11.4f}")
mobile = S.after(S.SCENARIOS["covariate"])[0]
print(f"covariate scenario, device: PSI {psi(S.X[S.ref].device, mobile.device):.3f}")
