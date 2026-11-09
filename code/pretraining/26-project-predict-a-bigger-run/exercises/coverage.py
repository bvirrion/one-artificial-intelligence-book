from _small import ROWS
from lab.scaling import GRIDS, GridPoint, bootstrap_law, fit_best, run_point

checks = [GridPoint.tier(t, 2**22) for t in ("G1", "G3", "G4")] + [GridPoint.tier("G5", 2**20)]
checks.append(GRIDS["next"][0])  # G5 on 2,097,152 tokens (ch. 20)
runs = {f"{p.name} on {p.tokens:,}": run_point(next(q for name in ("core", "extra", "next") for q in GRIDS[name]
                                                     if (q.name, q.tokens, q.seed) == (p.name, p.tokens, 1)))
        for p in checks}
for form in ("kaplan", "hoffmann", "line"):
    law, samples = fit_best(ROWS, form), bootstrap_law(ROWS, form, n=1000, seed=0)
    inside = 0
    for name, r in runs.items():
        P, D, y = r["parameters"], r["tokens_seen"], r["held_out"]
        low, high = samples.interval(P, D)
        inside += low <= y <= high
        print(f"{form:9s}{name:22s}predicted {law.predict(P, D):.3f} ({low:.3f} to {high:.3f}); actual {y:.4f}")
    print(f"{form:9s}{inside} of {len(runs)} inside their 90 % intervals")
