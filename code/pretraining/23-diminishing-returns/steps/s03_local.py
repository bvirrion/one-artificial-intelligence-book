import numpy as np
from lab.scaling import C1, GRIDS, fit_best, isoflop_minimum, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]  # what the laws were fitted to: not the third budget
laws = {form: fit_best(rows, form) for form in ("hoffmann", "kaplan")}
BUDGETS = (("budget", C1), ("budget4", 4 * C1), ("budget16", 16 * C1))
print(f"{'budget':>10s}{'optimum P':>11s}{'tokens':>12s}{'loss':>8s}{'floor form':>12s}{'Kaplan':>8s}")
optima = []
for name, C in BUDGETS:
    P, D, loss = isoflop_minimum([run_point(p) for p in GRIDS[name]], C)
    optima.append(loss)
    print(f"{C:10.3g}{P:11,.0f}{D:12,.0f}{loss:8.3f}" + "".join(f"{law.predict(P, D):10.3f}" for law in laws.values()))
near = {s: [run_point(p) for p in GRIDS["budget"] + GRIDS["budget_seeds"] if p.seed == s
            and p.d in (32, 40, 48) and p.blocks <= 2] for s in (1, 2, 3)}  # G1, d40h2N2, G2: the first optimum's
spread = np.std([isoflop_minimum(near[s], C1)[2] for s in (1, 2, 3)], ddof=1)
print(f"a doubling buys {(optima[0] - optima[1]) / 2:.3f} over the first two, {(optima[1] - optima[2]) / 2:.3f} "
      f"over the next two; one optimum is noisy by {spread:.3f} over seeds, so each gain by {spread / np.sqrt(2):.3f}")
