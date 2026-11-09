import numpy as np
from lab.scaling import GRIDS, bootstrap_law, fit_best, fit_law, pool, run_point

rows = pool()
TARGET = (934_656, 2**22)
law = fit_best(rows)
other = {(r["name"], r["tokens_seen"], r["point"]["seed"]): r
         for name in ("extra", "budget_seeds", "seeds") for r in map(run_point, GRIDS[name])}


def with_seed(k):
    """The pool with every run that has a seed k replaced by it: the same design, a second draw of the noise."""
    return [other.get((r["name"], r["tokens_seen"], k), r) for r in rows]


def residual_bootstrap(n=1000, seed=0):
    """Resample the fit's residuals onto its predictions and refit: every run keeps its place in the design."""
    rng = np.random.default_rng(seed)
    fitted = np.array([law.predict(r["parameters"], r["tokens_seen"]) for r in rows])
    resid = np.array([r["held_out"] for r in rows]) - fitted
    start = [law.params["E"], np.log(law.params["A"]), law.params["a"], np.log(law.params["B"]), law.params["b"]]
    laws = []
    for _ in range(n):
        fake = [{**r, "held_out": y} for r, y in zip(rows, fitted + rng.choice(resid, len(rows)), strict=True)]
        laws.append(fit_law(fake, start=start))
    return laws


runs = bootstrap_law(rows, n=1000, seed=0)
resid = residual_bootstrap()
print(f"{len([k for k in other if k[2] == 2])} of the {len(rows)} runs have seeds 2 and 3")
print(f"{'':14s}{'E':>14s}{'b':>14s}{'target':>14s}")
for label, values in (("runs", [runs.param("E"), runs.param("b"), runs.predict(*TARGET)]),
                      ("residuals", [np.array([w.params[k] for w in resid]) for k in ("E", "b")]
                       + [np.array([w.predict(*TARGET) for w in resid])])):
    cells = [f"{lo:.3f}-{hi:.3f}" for lo, hi in (np.percentile(v, [5, 95]) for v in values)]
    print(f"90 %, {label:9s}" + "".join(f"{c:>14s}" for c in cells))
for k in (1, 2, 3):
    fit = law if k == 1 else fit_best(with_seed(k))
    print(f"seed {k} where run{'':4s}{fit.params['E']:14.3f}{fit.params['b']:14.3f}{fit.predict(*TARGET):14.3f}")
