import torch
from lab.toy2d import mixture, modes_covered
from s01_1d import d_loss, g_loss, mlp, train
from torch import nn

RING, Z = mixture("ring8"), 8  # the target, and the noise dimension
SETUPS = {"tanh, equal rates": (nn.Tanh, 64, 1e-3),
          "ReLU, generator 10x slower": (nn.ReLU, 128, 1e-4)}


def ring(n, g):
    return RING.sample(n, g)


def run(act, width, g_lr, steps=12000, d_steps=1, every=1500, seed=0):
    """The game of s01 on the ring; every `every` steps: covered modes and both losses."""
    G, D = mlp(Z, 2, width, seed, act), mlp(2, 1, width, seed + 1, act)
    opt = torch.optim.Adam(G.parameters(), lr=g_lr, betas=(0.5, 0.999))
    g = torch.Generator().manual_seed(9)
    probe, real = torch.randn(4000, Z, generator=g), ring(4000, g)
    history = []

    def record(step):
        if step % every == 0:
            with torch.no_grad():
                fake = G(probe)
                counts = modes_covered(fake, RING)["counts"]
                losses = d_loss(D, real, fake).item(), g_loss(D, fake).item()
            history.append((step, [k for k, c in enumerate(counts) if c >= 125], *losses))

    train(G, D, ring, steps, d_steps=d_steps, z_dim=Z, seed=seed, every=record, opt_g=opt)
    return G, history


if __name__ == "__main__":
    for name, setup in SETUPS.items():
        print(name)
        for step, modes, dl, gl in run(*setup)[1]:
            print(f"  step {step:5d}: D loss {dl:.3f}, G loss {gl:.3f}, modes {modes}")
