import math

import torch
from s01_baseline import S, quality, trained
from s05_euler_heun import S_MAX, karras_grid, solve


def uniform_t_grid(n):  # DDIM's grid: steps evenly spaced in k, as noise levels
    ab = S.alpha_bar[torch.linspace(S.T, 1, n).round().long()]
    return ((1 - ab) / ab).sqrt().tolist() + [0.0]


def skip_high_grid(n, top=2.0):  # one jump from S_MAX to top, then rho = 7 below it
    return [S_MAX] + karras_grid(n - 1, top=top)


def local_errors(model, x, grid):
    """Each Euler step's distance to 20 Heun substeps over the same interval, from the same
    point, averaged over the points and measured in x; the run follows the Euler path."""
    errors = []
    for s, s_next in zip(grid[:-1], grid[1:], strict=True):
        fine = torch.linspace(s, s_next, 21, dtype=torch.float64).tolist()
        euler, exact = solve(model, x, [s, s_next]), solve(model, x, fine, heun=True)
        errors.append(float((euler - exact).norm(dim=1).mean()) / math.sqrt(1 + s_next ** 2))
        x = euler / math.sqrt(1 + s_next ** 2)
    return errors


if __name__ == "__main__":
    model, x = trained(), torch.randn(1000, 2, generator=torch.Generator().manual_seed(1))
    for name, grid in (("uniform in k", uniform_t_grid(20)), ("rho = 7", karras_grid(20))):
        e = local_errors(model, x, grid)
        high = sum(v for v, s in zip(e, grid, strict=False) if s > 1) / sum(e)
        print(f"{name:12s}: summed local error {sum(e):.3f},"
              f" share above sigma 1 {high:.2f};"
              f" {sum(s > 1 for s in grid)} of 20 steps above it")
    x = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    print("skipping to sigma 2, 20 calls:", quality(solve(model, x, skip_high_grid(20))))
