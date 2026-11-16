"""The training log-likelihood of the kernel estimate against the log of each point's own bump."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_points import points  # noqa: E402
from s03_kernels import kde_log_density  # noqa: E402

train, _ = points()
for h in (0.003, 0.001):
    own = -math.log(len(train) * 2 * math.pi * h ** 2)
    ll = kde_log_density(train, train, h).mean().item()
    print(f"h = {h}: own bump {own:.3f}, training log-likelihood {ll:.3f}, gap {ll - own:.3f}")
