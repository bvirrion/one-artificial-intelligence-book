from _small import AT, ROWS, actual
from lab.scaling import bootstrap_law, fit_best, interval_score, loo_error

y = actual()
for form in ("kaplan", "hoffmann", "line"):
    law, samples = fit_best(ROWS, form), bootstrap_law(ROWS, form, n=1000, seed=0)
    low, high = samples.interval(*AT)
    extra = 1.645 * loo_error(ROWS, form)  # a run's own scatter about the law, as leave-one-out measured it
    wide = (min(low, law.predict(*AT) - extra), max(high, law.predict(*AT) + extra))
    for name, (lo, hi) in (("bootstrap", (low, high)), ("widened", wide)):
        print(f"{form:9s}{name:10s}{lo:.3f} to {hi:.3f}  inside {lo <= y <= hi}  score {interval_score(lo, hi, y):.3f}")
