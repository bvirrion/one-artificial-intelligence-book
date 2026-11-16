"""Exercise 7: sampling with the exact marginal velocity of the ring (no network), by Euler
from 1 to 100 calls."""
import _path  # noqa: F401
import torch
from s05_floor import marginal_velocity
from s07_sample import quality


def euler(x, steps):
    for i in range(steps):
        x = x - marginal_velocity(x, torch.full((len(x),), 1 - i / steps)).float() / steps
    return x


noise = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
for calls in (1, 2, 4, 10, 20, 100):
    print(f"exact field, {calls:3d} Euler calls: {quality(euler(noise, calls))}")
