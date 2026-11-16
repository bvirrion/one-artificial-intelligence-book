"""Exercise 4: WGAN-GP on the ring with one critic step per generator step, as in s09, and with five,
the paper's default; 2,000 generator steps, seed 0, otherwise the loop of s07."""
import _path  # noqa: F401
import torch
from lab.toy2d import modes_covered
from s05_gp import gradient_penalty
from s07_r1 import RING, Z, mlp, update
from s09_compare_ring import wgan_d, wgan_g


def run(k, steps=2000, n=256, seed=0):
    G, D = mlp(Z, 128, seed), mlp(2, 128, seed + 1)
    G[4] = torch.nn.Linear(128, 2)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
    g, d_loss = torch.Generator().manual_seed(seed), wgan_d(gradient_penalty)
    probe, log = torch.randn(4000, Z, generator=torch.Generator().manual_seed(9)), []
    for step in range(1, steps + 1):
        for _ in range(k):
            fake = G(torch.randn(n, Z, generator=g))
            update(opt_d, d_loss(D, RING.sample(n, g), fake.detach(), g))
        update(opt_g, wgan_g(D, fake))
        if step % 500 == 0:
            with torch.no_grad():
                log.append(modes_covered(G(probe), RING))
    return log


for k in (1, 5):
    log = run(k)
    print(f"{k} critic step(s): modes every 500 steps", " ".join(str(r["modes"]) for r in log),
          f"; on a cluster {log[-1]['quality']:.2f}")
