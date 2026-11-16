"""The histogram of s02 with a pseudo-count alpha added to every cell, for four cell counts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s02_histogram as H  # noqa: E402
from s01_points import points  # noqa: E402

train, test = points()
print("bins  alpha    train ll  test ll")
for bins in (10, 20, 30, 60):
    H.BINS = bins
    area = (2 * H.LIM / bins) ** 2
    counts = H.fit(train) * len(train) * area
    for alpha in (0.0, 0.01, 0.1, 1.0):
        density = (counts + alpha) / ((len(train) + alpha * bins * bins) * area)
        tr = H.log_likelihood(density, train).mean().item()
        te = H.log_likelihood(density, test).mean().item()
        print(f"{bins:4d}  {alpha:5.2f}  {tr:8.3f}  {te:8.3f}")
