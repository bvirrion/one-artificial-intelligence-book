"""Exercise 1 and problem questions 5 and 17: k equal directions out of d = 64, along the axes and rotated."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_detector import spread  # noqa: E402
from s07_vicreg import directions  # noqa: E402

if __name__ == "__main__":
    d, g = 64, torch.Generator().manual_seed(0)
    noise = torch.randn(10_000, d, generator=g)
    rotation, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    print(" k   spread   sqrt(k)/d   rotated")
    for k in (1, 2, 4, 16, 64):
        z = torch.cat([noise[:, :k], torch.zeros(10_000, d - k)], 1)
        print(f"{k:2d}   {spread(z):.4f}   {k ** 0.5 / d:.4f}      {spread(z @ rotation):.4f}")
    cloud = noise[:500]
    print(f"isotropic cloud of 500 rows: spread {spread(cloud):.4f}, "
          f"{directions(cloud)} of {d} directions for 99% of the variance")
