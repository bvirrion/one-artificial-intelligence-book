"""Exercise 6: the policy trained for 4,000 steps instead of 12,000 (cached)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402
import policy  # noqa: E402

for steps in (4000, 12000):
    pol = policy.trained(steps=steps)
    settings = {"shift": 0.0, "dagger": 0, **({"steps": steps} if steps != 12000 else {})}
    r = acceptance.result(settings)
    print(f"{steps:5d} steps: loss {pol.report['loss']:.3f}, {r.success.sum():3d} of 100")
