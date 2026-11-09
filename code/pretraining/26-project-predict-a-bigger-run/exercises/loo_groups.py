import numpy as np
from _small import ROWS
from lab.scaling import fit_best, loo_error

groups = sorted({(r["name"], r["tokens_seen"]) for r in ROWS}, key=lambda g: (g[1], g[0]))
print(f"{len(ROWS)} runs in {len(groups)} groups of size and length")
for form in ("hoffmann", "kaplan", "line"):
    errors = []
    for g in groups:  # leave out every seed of one size and length at once
        rest = [r for r in ROWS if (r["name"], r["tokens_seen"]) != g]
        law = fit_best(rest, form)
        errors += [law.predict(r["parameters"], r["tokens_seen"]) - r["held_out"] for r in ROWS
                   if (r["name"], r["tokens_seen"]) == g]
    print(f"{form:9s} leave one run out {loo_error(ROWS, form):.3f}; leave one group out "
          f"{np.sqrt(np.mean(np.square(errors))):.3f}")
