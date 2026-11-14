from lab.evalstats import holm
from proxies import STEPS, best_of, policy
from scipy import stats

N, THRESHOLD = 40, 0.80
model = policy(seed=1)
right = {s: sum(best_of(model, s, N, 64, seed=6)[1]) for s in STEPS}
above = [stats.binom.sf(right[s] - 1, N, THRESHOLD) for s in STEPS]  # H0: score <= threshold
below = [stats.binom.cdf(right[s], N, THRESHOLD) for s in STEPS]  # H0: score >= threshold
flags = holm(above)
for s, a, b, f in zip(STEPS, above, below, flags, strict=True):
    print(f"{s}: {right[s]:2}/{N}  p(above) {a:.2g}  p(below) {b:.2g}"
          f"  above alone: {a < 0.05}  above after Holm: {f}")
cleared = [s for s, b in zip(STEPS, below, strict=True) if b < 0.05]
print(f"steps shown above: {sum(flags)} of {len(STEPS)}; steps shown below: {cleared}")
print(f"the chain needs every step, so it is cleared by one: {bool(cleared)}")
