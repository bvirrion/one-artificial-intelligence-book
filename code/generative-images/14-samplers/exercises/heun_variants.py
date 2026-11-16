"""Exercise 4: Heun on the rho = 7 grid with 6 noise levels (11 calls), with one of its steps
made an Euler step (10 calls), with two of them, and Euler alone (11 calls); and the levels."""
import math

import _path  # noqa: F401
import torch
from s01_baseline import quality, trained
from s05_euler_heun import karras_grid, solve

model, x = trained(), torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
grid = karras_grid(6)
print("levels:", " ".join(f"{s:.3g}" for s in grid))


def mixed(euler_at):
    """Heun on every step of the grid except the steps numbered in euler_at."""
    y = x
    for i, (s, s_next) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
        y = solve(model, y, [s, s_next], heun=i not in euler_at)
        y = y / math.sqrt(1 + s_next ** 2)  # back to x for the next call
    return y


print("Heun throughout:      ", quality(solve(model, x, grid, heun=True)))
for i in range(5):
    print(f"Euler on step {i + 1} only: ", quality(mixed({i})))
print("Euler on steps 4 and 5:", quality(mixed({3, 4})))
print("Euler throughout:     ", quality(solve(model, x, karras_grid(11))))
