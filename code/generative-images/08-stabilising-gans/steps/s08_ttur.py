import torch
from s01_lines import mlp
from s07_r1 import nonsat_d, nonsat_g, update
from torch import nn


def one_d(d_lr, g_lr, steps=4000, n=256, seed=0):
    """Chapter 7's 1D game, N(1.5, 0.5^2), one discriminator step per generator step."""
    G, D = mlp(1, 32, seed, nn.Tanh), mlp(1, 32, seed + 1, nn.Tanh)
    opt_g = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))
    g, probe = torch.Generator().manual_seed(seed), torch.randn(20000, 1)
    trace, d_loss = [], nonsat_d()
    for step in range(1, steps + 1):
        fake = G(torch.randn(n, 1, generator=g))
        real = 1.5 + 0.5 * torch.randn(n, 1, generator=g)
        update(opt_d, d_loss(D, real, fake.detach(), g))
        update(opt_g, nonsat_g(D, fake))
        if step % 500 == 0:
            with torch.no_grad():
                x = G(probe)
            trace.append(f"{x.mean():.2f}/{x.std():.2f}")
    return trace


if __name__ == "__main__":
    for d_lr, g_lr in ((1e-3, 1e-3), (1e-3, 2.5e-4), (4e-3, 1e-3)):
        print(f"D {d_lr:.0e}, G {g_lr:.1e}: mean/sd every 500 steps", *one_d(d_lr, g_lr))
    print("target 1.50/0.50")
