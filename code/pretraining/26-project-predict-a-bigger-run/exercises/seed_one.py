from _small import AT, ROWS, actual
from lab.scaling import bootstrap_law, fit_best

one = [r for r in ROWS if r["point"]["seed"] == 1]
y = actual()
for label, rows in (("all 13 runs", ROWS), (f"seed 1 only, {len(one)} runs", one)):
    for form in ("kaplan", "line"):
        law, samples = fit_best(rows, form), bootstrap_law(rows, form, n=1000, seed=0)
        low, high = samples.interval(*AT)
        print(f"{label:22s}{form:8s}{law.predict(*AT):.3f} ({low:.3f} to {high:.3f}), width {high - low:.3f}, "
              f"actual inside {low <= y <= high}")
