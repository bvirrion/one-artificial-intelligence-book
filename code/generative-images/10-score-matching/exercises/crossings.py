"""Exercise 7: how often do Langevin chains with the exact score of two_modes cross from one
mode to the other? 4,000 chains, step 0.01, 20,000 steps, counted every 10 steps."""
import _path  # noqa: F401
import torch
from s07_one_level import langevin
from s08_weights import TWO

g = torch.Generator().manual_seed(4)
x = 6 * torch.rand(4000, 2, generator=g) - 3
x = langevin(TWO.score, x, 0.01, 1000, g)  # settle into a mode first
side, to_left, to_right = x[:, 0] < 0, 0, 0
for _ in range(2000):
    x = langevin(TWO.score, x, 0.01, 10, g)
    now = x[:, 0] < 0
    to_left += int((now & ~side).sum())
    to_right += int((~now & side).sum())
    side = now
print(f"left share after 21,000 steps {side.float().mean():.3f}")
print(f"in 20,000 steps of 4,000 chains: {to_left} crossings to the left, {to_right} to the right")
