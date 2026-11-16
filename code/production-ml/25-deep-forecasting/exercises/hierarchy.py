"""Exercise 8: a store's total from its 75 item forecasts. Adding medians and adding
0.9 quantiles, against the store totals actually sold."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from demand import ACTUAL, forecasts  # noqa: E402

total = ACTUAL.reshape(5, 20, 75, 14).sum(axis=2)  # (origin, store, horizon)
for a in (0.5, 0.9):
    q = forecasts("gbm", ids=True, objective="quantile", alpha=a)[0]
    summed = q.reshape(5, 20, 75, 14).sum(axis=2)
    print(f"sum of the items' {a} quantiles: store totals at or below it on "
          f"{np.mean(total <= summed):.3f} of store-days; summed / sold "
          f"{summed.sum() / total.sum():.3f}")
mean = forecasts("gbm", ids=True)[0].reshape(5, 20, 75, 14).sum(axis=2)
print(f"sum of the squared-error forecasts: summed / sold {mean.sum() / total.sum():.3f}, "
      f"store totals at or below it on {np.mean(total <= mean):.3f} of store-days")
rel = (total - mean) / mean
print(f"store totals around the summed forecast: 10th and 90th percentiles of the "
      f"relative error {np.quantile(rel, 0.1):+.3f} and {np.quantile(rel, 0.9):+.3f}")
