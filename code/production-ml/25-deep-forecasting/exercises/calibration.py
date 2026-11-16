"""Exercise 6: how often sales land at or below each quantile forecast, by horizon and by
tier of volume."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from demand import ACTUAL, TIER, forecasts  # noqa: E402

for a in (0.5, 0.75, 0.9, 0.95):
    q = forecasts("gbm", ids=True, objective="quantile", alpha=a)[0]
    inside = ACTUAL <= q
    by_h = inside.mean(axis=(0, 1))
    tiers = " ".join(f"{inside[:, TIER == k].mean():.3f}" for k in range(3))
    below = (ACTUAL < q)[:, TIER == 0].mean()  # strictly: a zero forecast covers nothing
    print(f"level {a}: overall {inside.mean():.3f}; days 1, 7, 14: {by_h[0]:.3f} "
          f"{by_h[6]:.3f} {by_h[13]:.3f}; tiers {tiers}; slow series strictly below "
          f"{below:.3f}")
