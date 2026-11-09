from lab.scaling import GRIDS, bootstrap_law, budget_of, compute_optimal, fit_best, marginal_value, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]
C0 = min(map(budget_of, rows))
BUDGETS = [C0 * 4**k for k in range(5)]  # from the cheapest run, two doublings at a time, past the grid's end
print(f"{'C = 6PD':>9s}{'':3s}{'floor form: P':>15s}{'loss':>7s}{'a doubling buys':>24s}"
      f"{'Kaplan: P':>12s}{'loss':>7s}{'a doubling buys':>24s}")
tables = {}
for form in ("hoffmann", "kaplan"):
    law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=200, seed=0)
    tables[form] = [(compute_optimal(law, m["budget"])[0], m) for m in marginal_value(samples, BUDGETS)]
for C, (P1, f), (P2, k) in zip(BUDGETS, tables["hoffmann"], tables["kaplan"], strict=True):
    inside = " " if C <= max(map(budget_of, rows)) else "*"
    print(f"{C:9.3g}{inside:>3s}{P1:15,.0f}{f['loss']:7.3f}  {f['gain']:.3f} ({f['low']:.3f} to {f['high']:.3f})"
          f"{P2:12,.0f}{k['loss']:7.3f}  {k['gain']:.3f} ({k['low']:.3f} to {k['high']:.3f})")
print("loss and P: the full fit's optimum and the resamples' median loss; a doubling: median, 90 % over runs;"
      " * past the grid's largest budget")
