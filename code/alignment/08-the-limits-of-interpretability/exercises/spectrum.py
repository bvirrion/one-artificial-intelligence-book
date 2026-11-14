"""Exercise 5: why the untrained model's dictionary leaves less unexplained. How much of the
activations at chapter 6's site the current token predicts, and the token and its position
together, on BASE and on the untrained model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dicts import activations  # noqa: E402


def residual(x, keys):
    """x minus the mean of x over the rows that share its key."""
    sums = torch.zeros(int(keys.max()) + 1, x.shape[1]).index_add_(0, keys, x)
    counts = torch.bincount(keys, minlength=len(sums)).clamp(min=1)[:, None]
    return x - (sums / counts)[keys]


print("model       variance explained by the token   by the token and its position")
for name, untrained in (("BASE", False), ("untrained", True)):
    x, ids = activations(untrained, "val", windows=256, seed=3)
    x = x - x.mean(0)
    left = residual(x, ids.flatten())
    both = residual(left, torch.arange(len(x)) % ids.shape[1])
    total = (x**2).sum()
    print(f"{name:10} {1 - (left**2).sum() / total:33.2f}   {1 - (both**2).sum() / total:29.2f}")
