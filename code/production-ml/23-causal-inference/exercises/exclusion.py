"""Exercise 7: a nudge that also raises spend by itself, by 0, 0.5 and 1 per user."""
import numpy as np
from lab import shopworld

for direct in (0.0, 0.5, 1.0):
    est = []
    for seed in range(100):
        t = shopworld.nudge_trial(seed=seed)
        t["Y"] = t.Y + direct * t.Z  # the e-mail itself carries an offer
        on, off = t[t.Z == 1], t[t.Z == 0]
        est.append((on.Y.mean() - off.Y.mean()) / (on.D.mean() - off.D.mean()))
    print(f"direct effect {direct:.1f}: Wald mean {np.mean(est):+.2f} over 100 trials "
          f"(truth +4.00)")
