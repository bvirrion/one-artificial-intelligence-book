"""200 digits from the masked model at 1, 2, 4, 16 and 64 steps: the share of ink pixels
and the mean distance to the nearest training digit, against the test digits."""
import _path  # noqa: F401
import torch
from s03_digits import TEST, TRAIN, digits_model, sample


def describe(x):
    x = x.double()
    ink = float((x > 8).double().mean())
    near = float(torch.cdist(x, TRAIN.double()).min(1).values.mean())
    return f"ink {ink:.3f}, nearest training digit {near:.1f}"


model, _ = digits_model()
print(f"test digits:  {describe(TEST[:200])}")
for steps in (1, 2, 4, 16, 64):
    x = sample(model, 200, steps, torch.Generator().manual_seed(13))
    print(f"{steps:2d} steps:     {describe(x)}")
