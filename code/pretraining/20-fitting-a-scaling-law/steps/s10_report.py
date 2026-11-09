import numpy as np
from lab.scaling import GRIDS, bootstrap_law, fit_best, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]  # the 17 runs and the one chosen next
TARGET = (934_656, 2**22)
for form in ("hoffmann", "kaplan"):
    law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
    shown = ", ".join(f"{k} {v:.3g} ({lo:.3g} to {hi:.3g})" for k, v in law.params.items()
                      for lo, hi in [np.percentile(samples.param(k), [5, 95])] if k not in ("A", "B", "Pc", "Dc"))
    lo, hi = samples.interval(*TARGET)
    print(f"{form}: {shown}; rmse {law.rmse:.4f}")
    print(f"  G5 on 4,194,304 tokens: {law.predict(*TARGET):.3f}, 90 % over runs {lo:.3f} to {hi:.3f}")
P, D = (np.array([r[k] for r in rows]) for k in ("parameters", "tokens_seen"))
print(f"fitted on {len(rows)} runs, seed 1: P {P.min():,} to {P.max():,}, D {D.min():,} to {D.max():,}, "
      f"{(D / P).min():.1f} to {(D / P).max():.0f} tokens a parameter; one corpus, one tokeniser, one recipe")
