import torch
from lab.toy2d import mixture, modes_covered
from s01_lines import mlp
from torch.nn.functional import logsigmoid

RING, Z = mixture("ring8"), 8


def r1_penalty(D, x, gamma):
    """gamma / 2 * E |grad D(x)|^2 on real data only."""
    x = x.detach().requires_grad_(True)
    grad = torch.autograd.grad(D(x).sum(), x, create_graph=True)[0]
    return gamma / 2 * (grad ** 2).sum(1).mean()


def nonsat_d(gamma=0.0):
    """Chapter 7's discriminator loss, with an R1 term when gamma > 0."""
    def loss(D, real, fake, g):
        d = -logsigmoid(D(real)).mean() - logsigmoid(-D(fake)).mean()
        return d + (r1_penalty(D, real, gamma) if gamma else 0)
    return loss


def nonsat_g(D, fake):
    return -logsigmoid(D(fake)).mean()


def update(opt, loss):
    opt.zero_grad()
    loss.backward()
    opt.step()


def train_gan(d_loss, g_loss, D=None, after_d=None, steps=4000, g_lr=1e-4, d_lr=1e-3, n=256,
              seed=0, every=1000):
    """Chapter 7's collapsing set-up (ReLU, width 128, slow generator); coverage logged."""
    G, D = mlp(Z, 128, seed), D or mlp(2, 128, seed + 1)
    G[4] = torch.nn.Linear(128, 2)  # the generator draws points in the plane
    opt_g = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=d_lr, betas=(0.5, 0.999))
    g = torch.Generator().manual_seed(seed)
    probe, log = torch.randn(4000, Z, generator=torch.Generator().manual_seed(9)), []
    for step in range(1, steps + 1):
        fake = G(torch.randn(n, Z, generator=g))
        update(opt_d, d_loss(D, RING.sample(n, g), fake.detach(), g))
        if after_d:
            after_d(D)
        update(opt_g, g_loss(D, fake))  # against the updated discriminator
        if step % every == 0:
            with torch.no_grad():
                log.append(modes_covered(G(probe), RING))
    return G, log


if __name__ == "__main__":
    for gamma in (0.0, 0.1, 1.0):
        log = train_gan(nonsat_d(gamma), nonsat_g)[1]
        modes = " ".join(str(r["modes"]) for r in log)
        print(f"R1 weight {gamma:3.1f}: modes every 1,000 steps {modes};"
              f" on a cluster {log[-1]['quality']:.2f}")
