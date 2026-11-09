"""The weekend problem: a split of 1e22 FLOPs under Besiroglu and colleagues' law, its spread when the parameters
are drawn from their standard errors (independently: the paper's correlations are not printed), and the cost of a
model twice or half the optimal size."""
import numpy as np
from lab.scaling import Law, compute_optimal

MEAN = dict(E=1.8172, A=482.01, a=0.3478, B=2085.43, b=0.3658)
SE = dict(E=0.03, A=124.58, a=0.02, B=1293.23, b=0.02)
C = 1e22
law = Law("hoffmann", MEAN, rmse=float("nan"), n=0)
P0, D0 = compute_optimal(law, C)
L0 = law.predict(P0, D0)
print(f"1. optimum P {P0:.3e} on D {D0:.3e}, {D0 / P0:.1f} tokens a parameter, loss {L0:.4f}")
rng = np.random.default_rng(19)
draws = []
for _ in range(4000):
    params = {k: rng.normal(MEAN[k], SE[k]) for k in MEAN}
    if min(params.values()) <= 0:
        continue
    draws.append(compute_optimal(Law("hoffmann", params, float("nan"), 0), C))
P, D = np.array(draws).T
lo, hi = np.percentile(P, [10, 90])
print(f"2. {len(draws)} draws: P from {lo:.3e} to {hi:.3e} (10th to 90th percentile), "
      f"{np.percentile(D / P, 10):.1f} to {np.percentile(D / P, 90):.1f} tokens a parameter")
for k in (2.0, 0.5):
    Lk = law.predict(k * P0, D0 / k)
    need = (MEAN["B"] / (L0 - MEAN["E"] - MEAN["A"] * (k * P0) ** -MEAN["a"])) ** (1 / MEAN["b"])
    print(f"3. {k:g} times the size on the same budget: loss {Lk:.4f} (+{Lk - L0:.4f}); to reach {L0:.4f} it needs "
          f"{need:.3e} tokens, {6 * k * P0 * need / C:.3f} times the budget")
