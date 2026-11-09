"""Exercise 5: the limit kernel against the empirical kernel of one network of a million
units, at five angles."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_kernel import init  # noqa: E402
from s04_limit import limit  # noqa: E402
from s10_regression import ntk2  # noqa: E402

if __name__ == "__main__":
    angles = torch.tensor([0.0, 0.5, 1.0, 2.0, 3.0])
    x = torch.stack([angles.cos(), angles.sin()], 1) * math.sqrt(2)
    exact, sampled = limit(x[:1], x)[0], ntk2(init(1_000_000), x[:1], x)[0]
    print("angle   cos     limit     one network of 10^6 units")
    for a, e, s in zip(angles, exact, sampled, strict=True):
        print(f"{a:5.1f}{math.cos(a):8.3f}{e:10.5f}{s:12.5f}")
