import math

import torch
from lab.diffusion import ddim_grid, ddim_sample
from lab.flowmatch import ode_sample
from s01_baseline import S, quality, trained
from s03_ddim import ddim
from s05_euler_heun import B0, B1, karras_grid, solve

if __name__ == "__main__":
    model = trained()
    g = torch.Generator().manual_seed(1)
    ours = ddim(model, torch.randn(4000, 2, generator=g), ddim_grid(S.T, 50), g)
    lab = ddim_sample(model, S, (4000, 2), torch.Generator().manual_seed(1), steps=50)
    gap = float((ours - lab).abs().max())
    print(f"DDIM, 50 calls, ours against lab.diffusion: {gap:.1e}")

    def velocity(x, t, cond=None):  # chapter 13's probability flow ODE in t
        tt = float(t[0])
        beta, ab = B0 + (B1 - B0) * tt, math.exp(-(B0 * tt + (B1 - B0) * tt * tt / 2))
        return -0.5 * beta * x + 0.5 * beta * model(x, t) / math.sqrt(1 - ab)

    x = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    y = ode_sample(velocity, x.shape, None, method="heun", x_init=x,
                   time_grid=torch.linspace(1, 0.001, 51).tolist())  # stops short of t = 0
    print("lab.flowmatch, Heun in t, 100 calls:", quality(y))
    y = solve(model, x, karras_grid(51), heun=True)
    print("Heun in sigma, rho 7, 101 calls:    ", quality(y))
