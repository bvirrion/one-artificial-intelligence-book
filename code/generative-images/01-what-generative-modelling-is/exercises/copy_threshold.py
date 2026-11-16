"""The copy rate of s06 at three thresholds, and with a test set of 200 points."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_points import points  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402
from s06_copies import copy_rate  # noqa: E402

train, test = points()
sets = {"test points": test}
for h in (0.003, 0.05, 0.5):
    sets[f"bandwidth {h}"] = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))
print(f"{'':16} {'1 %':>6} {'5 %':>6} {'20 %':>6} {'5 %, 200 test':>14}")
for name, x in sets.items():
    rates = [copy_rate(x, train, test, share)[0] for share in (0.01, 0.05, 0.2)]
    small = [copy_rate(x, train, test[i * 200:(i + 1) * 200])[0] for i in range(10)]
    spread = f"{min(small):.3f}-{max(small):.3f}"
    print(f"{name:16} " + " ".join(f"{r:6.3f}" for r in rates) + f" {spread:>14}")
