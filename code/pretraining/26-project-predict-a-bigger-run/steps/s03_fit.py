from lab.scaling import GridPoint, bootstrap_law, fit_best, loo_error, size_of, small_pool

TARGET = GridPoint.tier("G5", 2**22)
rows = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)
at = (size_of(TARGET), TARGET.tokens)
fits = {}
print(f"{'form':10s}{'rmse':>7s}{'loo':>7s}{'target':>8s}{'90 % interval':>17s}  parameters")
for form in ("hoffmann", "kaplan", "line"):  # the rule, fixed here: predict with the lowest leave-one-out error
    law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
    low, high = samples.interval(*at, level=0.9)
    fits[form] = (loo_error(rows, form), law.predict(*at), low, high)
    shown = ", ".join(f"{k} {v:.3g}" for k, v in law.params.items())
    print(f"{form:10s}{law.rmse:7.3f}{fits[form][0]:7.3f}{fits[form][1]:8.3f}{low:9.3f} to {high:.3f}  {shown}")
chosen = min(fits, key=lambda form: fits[form][0])
print(f"chosen by leave-one-out error: {chosen}, {fits[chosen][1]:.3f} "
      f"({fits[chosen][2]:.3f} to {fits[chosen][3]:.3f})")
