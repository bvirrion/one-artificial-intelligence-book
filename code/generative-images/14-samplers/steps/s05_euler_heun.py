import math

import torch
from s01_baseline import quality, trained

B0, B1 = 0.1, 20.0  # chapter 13's VP SDE, the limit of the training schedule
S_MAX, S_MIN = math.sqrt(math.exp(B0 + (B1 - B0) / 2) - 1), 0.01


def t_of(s):  # alpha_bar(t) = exp(-(B0 t + (B1 - B0) t^2 / 2)) = 1 / (1 + s^2), solved for t
    c = (B1 - B0) / 2
    return (-B0 + math.sqrt(B0 * B0 + 4 * c * math.log(1 + s * s))) / (2 * c)


def denoise(model, y, s):
    """The guess of x0 from y = x / sqrt(alpha_bar), which is x0 plus noise of size s."""
    x = y / math.sqrt(1 + s * s)
    return y - s * model(x, torch.full((len(y),), t_of(s)))


def karras_grid(n, rho=7.0, top=S_MAX):  # n noise levels from top to S_MIN, then 0
    i = torch.arange(n, dtype=torch.float64) / (n - 1)
    s = (top ** (1 / rho) + i * (S_MIN ** (1 / rho) - top ** (1 / rho))) ** rho
    return s.tolist() + [0.0]


def solve(model, x, grid, heun=False, last_euler=True):
    """dy/ds = (y - denoise(y, s)) / s along grid, from y = x sqrt(1 + grid[0]^2)."""
    y = x * math.sqrt(1 + grid[0] ** 2)
    with torch.no_grad():
        for s, s_next in zip(grid[:-1], grid[1:], strict=True):
            d = (y - denoise(model, y, s)) / s
            y_next = y + (s_next - s) * d
            if heun and not (last_euler and s_next == 0):
                d_next = (y_next - denoise(model, y_next, s_next)) / s_next
                y_next = y + (s_next - s) * (d + d_next) / 2
            y = y_next
    return y


if __name__ == "__main__":
    model, x = trained(), torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    ref = solve(model, x, karras_grid(500), heun=True)  # 999 calls
    for calls in (11, 21, 51, 101):
        e = solve(model, x, karras_grid(calls))
        h = solve(model, x, karras_grid((calls + 1) // 2), heun=True)
        err = [float((y - ref).norm(dim=1).mean()) for y in (e, h)]
        print(f"{calls:3d} calls: Euler error {err[0]:.4f}, {quality(e)}")
        print(f"           Heun  error {err[1]:.4f}, {quality(h)}")
    bad = solve(model, x, karras_grid(10), heun=True, last_euler=False)
    nan = int(bad.isnan().any(1).sum())
    print(f"Heun with a last evaluation at sigma = 0: {nan} of 4000 nan")
