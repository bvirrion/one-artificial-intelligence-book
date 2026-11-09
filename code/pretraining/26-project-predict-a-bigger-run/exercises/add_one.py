from _small import AT, ROWS, actual
from lab.scaling import GRIDS, bootstrap_law, fit_best, run_point

y = actual()
extra = {f"{p.name} on {p.tokens:,}": run_point(p) for p in GRIDS["core"] + GRIDS["extra"] + GRIDS["next"]
         if p.seed == 1 and (p.tokens > 2**20 or p.name in ("G5",)) and p.tokens > 2**18}
print(f"actual {y:.4f}")
for name, run in [("none", None), *extra.items()]:
    rows = ROWS + ([run] if run else [])
    law, samples = fit_best(rows, "kaplan"), bootstrap_law(rows, "kaplan", n=1000, seed=0)
    low, high = samples.interval(*AT)
    print(f"add {name:20s}{law.predict(*AT):.3f} ({low:.3f} to {high:.3f}), error {law.predict(*AT) - y:+.3f}, "
          f"cold {run['seconds'] if run else 0:6.0f} s")
