"""A promotion no one randomised: 40 markets of the generated shop (chapter 23)."""
import numpy as np
from promo import ESTIMATORS, START, bootstrap, event_study, load, prepare

panel = load(seed=0, accelerate=0.3)  # opted-in markets speed up from week 18
m = prepare(panel)
for name, f in ESTIMATORS.items():
    est, low, high = bootstrap(m, f)
    print(f"{name:11s}: {est:+.4f} [{low:+.4f}, {high:+.4f}] in log orders; "
          f"truth {panel.attrs['true_effect']:+.4f}")
gap, half = event_study(panel)
for name, x in (("gap", gap), ("half-width", half)):
    print(f"event study, {name}:")
    for w in range(0, 52, 10):
        row = " ".join(f"{v:+.3f}" for v in x[w:w + 10])
        print(f"  weeks {w:2d}-{min(w + 9, 51):2d} {row}")
early, late = (np.polyfit(np.arange(a, b), gap[a:b], 1)[0] * 52
               for a, b in ((0, START - 12), (START - 12, START)))
print(f"before the start the gap grows {early:+.3f} a year in weeks 0-17, "
      f"{late:+.3f} in weeks 18-29")
