"""Exercise 7: the controller against the policy on the 100 starts: the paired interval of
the difference and the interval that ignores the pairing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402
import numpy as np  # noqa: E402

a = acceptance.result("controller").success.astype(float)
b = acceptance.result({"shift": 0.0, "dagger": 0}).success.astype(float)
lo, hi = acceptance.paired(a, b)
rng = np.random.default_rng(0)
gaps = [rng.choice(a, 100).mean() - rng.choice(b, 100).mean() for _ in range(10_000)]
ulo, uhi = np.quantile(gaps, [0.025, 0.975])
print(f"difference {a.mean() - b.mean():+.2f}; paired {lo:+.2f} to {hi:+.2f}, "
      f"unpaired {ulo:+.2f} to {uhi:+.2f}")
print(f"starts where they differ: {int(np.sum(a != b))} of 100")
