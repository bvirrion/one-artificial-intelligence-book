"""Why the distance test misses the digits' noisy copies, and a test that does not."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.images import load_digits  # noqa: E402
from s03_kernels import kde_log_density  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402
from s06_copies import copy_rate  # noqa: E402


def ratio(x, train):
    """Distance to the nearest training image over distance to the second nearest."""
    two = torch.cdist(x.double(), train.double()).topk(2, largest=False).values
    return two[:, 0] / two[:, 1]


train_x, _, test_x, _ = load_digits()
train, test = train_x.flatten(1), test_x.flatten(1)
print(f"test images: median ratio {ratio(test, train).median():.3f}")
print("bandwidth  test ll  copy rate  median ratio")
for h in (0.03, 0.05, 0.08, 0.1, 0.15):
    s = sample_kde(train, h, 397, torch.Generator().manual_seed(2))
    ll = kde_log_density(test, train, h).mean().item()
    print(f"{h:9.2f}  {ll:7.1f}  {copy_rate(s, train, test)[0]:9.3f}  "
          f"{ratio(s, train).median():12.3f}")
