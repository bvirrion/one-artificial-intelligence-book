import numpy as np
from lab.scaling import bootstrap_law, fit_best, pool

rows = pool()
TARGET = (934_656, 2**22)
law = fit_best(rows)
samples = bootstrap_law(rows, n=1000, seed=0)  # 1,000 resamples of the 17 runs, each refitted: about 10 s
print(f"{'':6s}{'fit':>10s}{'5 %':>10s}{'median':>10s}{'95 %':>10s}")
for name in ("E", "a", "b", "A", "B"):
    lo, mid, hi = np.percentile(samples.param(name), [5, 50, 95])
    print(f"{name:6s}{law.params[name]:10.4g}{lo:10.4g}{mid:10.4g}{hi:10.4g}")
lo, hi = samples.interval(*TARGET, level=0.9)
print(f"target G5 on 4,194,304 tokens: {law.predict(*TARGET):.3f}, 90 % interval {lo:.3f} to {hi:.3f}")
E = samples.param("E")
print(f"E on its lower bound of 0 in {np.mean(E < 1e-6):.1%} of the resamples; "
      f"under 1.5 in {np.mean(E < 1.5):.1%}")
