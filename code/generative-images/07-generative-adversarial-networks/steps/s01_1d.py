import torch
from torch import nn
from torch.nn import functional as F

MEAN, STD = 1.5, 0.5  # the target, N(1.5, 0.5^2)


def mlp(dim_in=1, dim_out=1, width=32, seed=0, act=nn.Tanh):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim_in, width), act(),
                         nn.Linear(width, width), act(), nn.Linear(width, dim_out))


def real(n, g):
    return MEAN + STD * torch.randn(n, 1, generator=g)


def d_loss(D, x, fake):
    """Logistic regression: real is class 1, generated is class 0."""
    return -F.logsigmoid(D(x)).mean() - F.logsigmoid(-D(fake)).mean()


def g_loss(D, fake, saturating=False):
    """Minimax: minimise log(1 - D). Non-saturating: minimise -log D."""
    logits = D(fake)
    return F.logsigmoid(-logits).mean() if saturating else -F.logsigmoid(logits).mean()


def train(G, D, sample, steps, d_steps=1, saturating=False, n=256, z_dim=1, seed=0,
          every=None, opt_g=None):
    """Alternate d_steps discriminator steps and one generator step; every(step) after."""
    g = torch.Generator().manual_seed(seed)
    opt_g = opt_g or torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
    for step in range(1, steps + 1):
        for _ in range(d_steps):
            fake = G(torch.randn(n, z_dim, generator=g)).detach()
            opt_d.zero_grad()
            d_loss(D, sample(n, g), fake).backward()
            opt_d.step()
        opt_g.zero_grad()
        g_loss(D, G(torch.randn(n, z_dim, generator=g)), saturating).backward()
        opt_g.step()
        if every is not None:
            every(step)


if __name__ == "__main__":
    G, D = mlp(seed=0), mlp(seed=1)
    probe = torch.randn(20000, 1, generator=torch.Generator().manual_seed(9))

    def report(step):
        if step % 500 == 0:
            with torch.no_grad():
                x, d_real = G(probe), torch.sigmoid(D(MEAN + STD * probe)).mean()
                d_fake = torch.sigmoid(D(x)).mean()
            print(f"step {step:4d}: samples mean {x.mean():5.2f} sd {x.std():4.2f};"
                  f" D on real {d_real:.2f}, on generated {d_fake:.2f}")

    train(G, D, real, 3000, d_steps=5, every=report)
