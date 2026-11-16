"""Exercise 6: the matured-label check on younger orders: earlier, noisier, more
biased."""
import drift_monitor as M
import numpy as np

w, X, score, t = M.shop()
print("age   reference AUC (checks before the incident)  alert below  first alert")
for age in (7, 15, 30):
    checks = {c: M.matured_auc(w, score, c, age=age, n_boot=1)[0]
              for c in range(215, 330, 5)}
    ref = np.array([v for c, v in checks.items() if c - age - 1 < M.INCIDENT])
    floor = ref.mean() - 3 * ref.std(ddof=1)
    late = [c for c, v in checks.items() if c - age - 1 >= M.INCIDENT and v < floor]
    first = late[0] if late else "-"
    print(f"{age:3d}   {ref.mean():.3f} +- {ref.std(ddof=1):.3f} over {len(ref):2d} checks"
          f"{floor:28.3f}  {first!s:>11}")
