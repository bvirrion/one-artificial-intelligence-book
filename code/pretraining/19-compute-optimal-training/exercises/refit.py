"""Exercise 4: the laws refitted with this chapter's twelve runs added to ch. 18's eight, and their optima."""
from lab.scaling import C1, GRIDS, compute_optimal, fit_law, isoflop_minimum, run_point

old = [run_point(p) for p in GRIDS["core"] + GRIDS["extra"]]
old = [r for r in old if r["point"]["seed"] == 1 and r["tokens_seen"] > 2**18]
new = [run_point(p) for p in GRIDS["budget"] + GRIDS["budget4"]]
seen = {(r["name"], r["tokens_seen"]) for r in old}
rows = old + [r for r in new if (r["name"], r["tokens_seen"]) not in seen and r["tokens_seen"] > 2**18]
print(f"{len(rows)} runs past 262,144 tokens")
for form in ("kaplan", "hoffmann"):
    law = fit_law(rows, form)
    print(f"{form:9s} rmse {law.rmse:.4f}: " + ", ".join(f"{k} {v:.4g}" for k, v in law.params.items()))
    for budget, name in ((C1, "budget"), (4 * C1, "budget4")):
        P, _, _ = isoflop_minimum([run_point(p) for p in GRIDS[name]], budget)
        Pf, Df = compute_optimal(law, budget)
        print(f"  {budget:.3e}: P {Pf:9,.0f} ({Pf / P - 1:+.0%} from the measured {P:,.0f}), "
              f"{Df / Pf:.1f} tokens a parameter")
