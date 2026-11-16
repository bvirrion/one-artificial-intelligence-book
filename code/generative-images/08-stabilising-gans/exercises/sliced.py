"""Exercise 6: the sliced 2-Wasserstein distance between the ring and the turned ring of s03,
against the number of random directions, five seeds each, on 4,000 points of each."""
import _path  # noqa: F401
import torch
from lab.genmetrics import sliced_wasserstein
from s03_critic import data, turned

g = torch.Generator().manual_seed(0)
x, y = data(4000, g), turned(4000, g)
other = data(4000, g)
for k in (1, 4, 16, 64, 256):
    vals = [sliced_wasserstein(x, y, torch.Generator().manual_seed(s), k) for s in range(5)]
    same = sliced_wasserstein(x, other, torch.Generator().manual_seed(0), k)
    print(f"{k:3d} directions: turned ring " + " ".join(f"{v:.3f}" for v in vals)
          + f";  two samples of the ring {same:.3f}")
