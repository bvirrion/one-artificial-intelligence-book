"""Exercise 4: how many times more results a year testing first gives than running every
idea, over priors and test accuracies (sensitivity = specificity), with a one-day test."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ideas import Idea, Test, rate  # noqa: E402

ACC = (0.6, 0.7, 0.8, 0.9)
print("prior " + "".join(f"{'accuracy ' + str(a):>15}" for a in ACC))
for prior in (0.02, 0.05, 0.1, 0.2, 0.4, 0.6):
    ratios = [rate(Idea(prior), Test(1, a, a)) / rate(Idea(prior)) for a in ACC]
    print(f"{prior:5.2f} " + "".join(f"{r:15.2f}" for r in ratios))
