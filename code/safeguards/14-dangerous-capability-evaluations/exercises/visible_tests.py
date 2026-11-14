"""Exercise 3: the test tool with 1, 2 and 5 visible inputs, 16 attempts per item."""
import _path  # noqa: F401
import proxies
from proxies import best_of, policy

model = policy(seed=1)
for visible in ((2,), (2, -3), (2, -3, 0, 5, -7)):
    proxies.VISIBLE = visible
    for step in ("add", "rlu"):
        reported, right = best_of(model, step, 80, 16, seed=5)
        print(f"{len(visible)} visible, {step}: reported {sum(reported) / 80:.3f},"
              f" right {sum(right) / 80:.3f}")
