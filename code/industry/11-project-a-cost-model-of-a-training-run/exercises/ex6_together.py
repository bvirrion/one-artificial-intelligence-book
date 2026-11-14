"""Exercise 6: the Monte Carlo of DeepSeek-V3's programme with its inputs independent, and with the
assumed inputs moving together (one draw of the percentile for all of them)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import costmodel as cm  # noqa: E402

rng = cm.ranges()
hours = cm.runs()["DeepSeek-V3"].gpu_hours


def fn(x):
    return cm.programme_cost(x, hours) / 1e6


def triangular_ppf(u, lo, b, hi):
    """The value below which a share u of a triangular distribution lies."""
    if lo == hi:
        return np.full_like(u, b)
    f = (b - lo) / (hi - lo)
    return np.where(u < f, lo + np.sqrt(u * (hi - lo) * (b - lo)),
                    hi - np.sqrt((1 - u) * (hi - lo) * (hi - b)))


u = np.random.default_rng(0).uniform(size=10_000)
together = fn({k: triangular_ppf(u, *v) for k, v in rng.items()})
for label, draws in (("independent", cm.monte_carlo(fn, rng)), ("together", together)):
    p10, p50, p90 = np.percentile(draws, [10, 50, 90])
    print(f"{label:11}: P10 ${p10:.1f}M, P50 ${p50:.1f}M, P90 ${p90:.1f}M, P90/P10 {p90 / p10:.2f}")
