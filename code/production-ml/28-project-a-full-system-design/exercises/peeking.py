"""Exercise: s08's test as an A/A test, looked at every day, over 200 salts."""
import numpy as np
from kit import always_valid_half, per_order, run_test
from lab import expsim

out = run_test(np.zeros(5_000, dtype=int), None)  # both arms today's rule
fixed = valid = 0
for s in range(200):
    arm = expsim.assign(np.arange(5_000), f"aa-{s}")
    hit_fixed = hit_valid = False
    for k in range(14):
        seen = out["orders"][k] > 0
        a = arm[seen]
        z = per_order(out["revenue"][k, seen], out["orders"][k, seen], a)
        r, half = expsim.difference(z, a), always_valid_half(z, a)
        hit_fixed |= r.p < 0.05
        hit_valid |= abs(r.estimate) > half
    fixed, valid = fixed + hit_fixed, valid + hit_valid
print(f"A/A tests called significant at some daily look, of 200: fixed-horizon "
      f"{fixed}, always-valid {valid}")
