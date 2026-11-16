"""The two-word names of s10 at 1 to 32 steps: the share of incoherent pairs, simulated, and
the formula 1 / (2 steps)."""
import _path  # noqa: F401
import torch
from s03_digits import sample
from s10_parallel import MASK, exact

for steps in (1, 2, 3, 4, 8, 16, 32):
    x = sample(exact, 40000, steps, torch.Generator().manual_seed(12), MASK, 2)
    mixed = ((x[:, 0] == 0) & (x[:, 1] == 3)) | ((x[:, 0] == 2) & (x[:, 1] == 1))
    print(f"{steps:2d} steps: incoherent {float(mixed.double().mean()):.4f},"
          f" formula {1 / (2 * steps):.4f}")
