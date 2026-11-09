"""Exercise: the marginal value in closed form, under the two fitted laws, against the table's medians."""
from lab.scaling import GRIDS, budget_of, compute_optimal, fit_best, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]
C0 = min(map(budget_of, rows))
floor, kaplan = fit_best(rows, "hoffmann"), fit_best(rows, "kaplan")
a, b, E = floor.params["a"], floor.params["b"], floor.params["E"]
aP, aD = kaplan.params["aP"], kaplan.params["aD"]
k_floor, k_kaplan = a * b / (a + b), aP * aD / (aP + aD)
print(f"floor form: a {a:.4f}, b {b:.4f}, E {E:.4f}; exponent of the reducible loss in C: {k_floor:.4f}")
print(f"Kaplan's form: aP {aP:.4f}, aD {aD:.4f}; exponent of the loss in C: {k_kaplan:.4f}")
for k in range(5):
    C = C0 * 4**k
    Lf = float(floor.predict(*compute_optimal(floor, C)))
    Lk = float(kaplan.predict(*compute_optimal(kaplan, C)))
    print(f"C {C:9.3g}: floor {Lf:.3f}, a doubling {(Lf - E) * (1 - 2**-k_floor):.3f};"
          f" Kaplan {Lk:.3f}, a doubling {Lk * (1 - 2**-k_kaplan):.3f}")
