import numpy as np
from lab.scaling import GridPoint, bootstrap_law, fit_best, flops_per_token, next_run, pool, run_point, size_of

rows = pool()
TARGET = (934_656, 2**22)
candidates = [GridPoint.tier(t, 2**21, evals=(2**18, 2**19, 2**20)) for t in ("G2", "G3", "G4", "G5")]
candidates.append(GridPoint.tier("G2", 2**22, evals=(2**18, 2**19, 2**20, 2**21)))
best, gains, var = next_run(rows, candidates, TARGET)  # 300 resamples, a run noise of 0.02
print(f"before: the target's sd over the resamples {np.sqrt(var):.4f}")
for point, gain in zip(candidates, gains, strict=True):
    print(f"  {point.name} on {point.tokens:>9,} tokens, {flops_per_token(point) * point.tokens:.2e} FLOPs: "
          f"sd after, expected {np.sqrt(var - gain):.4f}")
law, before = fit_best(rows), bootstrap_law(rows, n=1000, seed=0)
P = size_of(best)
lo, hi = before.interval(P, best.tokens)
r = run_point(best)  # the chosen run, trained once: about four minutes cold
print(f"chosen: {best.name} on {best.tokens:,}; predicted {law.predict(P, best.tokens):.3f} ({lo:.3f} to {hi:.3f}), "
      f"measured {r['held_out']:.4f}")
after = bootstrap_law(rows + [r], n=1000, seed=0)
for label, samples in (("before", before), ("after", after)):
    lo, hi = samples.interval(*TARGET)
    print(f"target {label}: sd {np.std(samples.predict(*TARGET), ddof=1):.4f}, 90 % {lo:.3f} to {hi:.3f}")
