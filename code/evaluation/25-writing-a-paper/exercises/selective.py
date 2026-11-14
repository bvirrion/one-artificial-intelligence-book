"""Exercise 6: the share of accepted papers a second committee rejects, against the rate of
acceptance, at the fitted subjective share, with the random baseline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from review import two_committees  # noqa: E402

for rate in (0.05, 0.10, 0.15, 0.227, 0.30, 0.40, 0.50):
    sim = two_committees(0.71, rate=rate)
    print(f"rate {rate:.3f}: rejected by the other {sim['rejected by the other']:.3f} "
          f"(random {1 - rate:.3f}), disagree {sim['disagree']:.3f}")
