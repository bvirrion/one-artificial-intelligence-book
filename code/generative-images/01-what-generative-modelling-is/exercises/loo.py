"""Choosing the bandwidth without a test set: each training point scored by the others."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_points import points  # noqa: E402
from s04_bandwidth import BANDWIDTHS  # noqa: E402


def loo_log_likelihood(train, h):
    d2 = torch.cdist(train.double(), train.double()) ** 2
    log_kernel = -d2 / (2 * h ** 2) - math.log(2 * math.pi * h ** 2)
    log_kernel.fill_diagonal_(-math.inf)  # a point does not vote for itself
    return (torch.logsumexp(log_kernel, dim=1) - math.log(len(train) - 1)).mean().item()


train, _ = points()
print("bandwidth  leave-one-out ll")
for h in BANDWIDTHS:
    print(f"{h:9.3f}  {loo_log_likelihood(train, h):8.3f}")
