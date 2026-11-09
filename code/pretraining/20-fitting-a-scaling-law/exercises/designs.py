"""Exercise 8: two designs from the pool, the grid of ch. 18 and the two budget sweeps of ch. 19, each fitted and
bootstrapped on its own, and their predictions for the target."""
from lab.scaling import GRIDS, bootstrap_law, fit_best, run_point

TARGET = (934_656, 2**22)


def runs(*names):
    seen = {}
    for name in names:
        for p in GRIDS[name]:
            if p.seed == 1 and p.tokens > 2**18:
                r = run_point(p)
                seen.setdefault((r["name"], r["tokens_seen"]), r)
    return list(seen.values())


for label, rows in (("grid (ch. 18)", runs("core", "extra")), ("sweeps (ch. 19)", runs("budget", "budget4"))):
    for form in ("hoffmann", "kaplan"):
        law, s = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
        lo, hi = s.interval(*TARGET)
        print(f"{label:16s}{len(rows):3d} runs, {form:9s} rmse {law.rmse:.4f}; target {law.predict(*TARGET):.3f} "
              f"({lo:.3f}-{hi:.3f})")
