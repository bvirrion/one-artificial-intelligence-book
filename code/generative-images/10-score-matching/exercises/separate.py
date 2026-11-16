"""Exercise 8: ten separate networks, one per noise level, against one noise-conditional network:
error at the smallest level by distance, and annealed sampling on two_modes."""
import _path  # noqa: F401
import torch
from s02_explicit import errors, score_net
from s08_weights import TWO
from s09_levels import SIGMAS, train_ncsn
from s10_annealed import annealed


def train_one(sigma, steps=4000, n=1024, seed=0):
    net, g = score_net(seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(steps):
        x = TWO.sample(n, g)
        z = torch.randn(x.shape, generator=g)
        loss = ((sigma * net(x + sigma * z) + z) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


nets = {round(s, 6): train_one(s) for s in SIGMAS.tolist()}
shared = train_ncsn(TWO)
smallest = SIGMAS[-1].item()
for name, score in (("separate", nets[round(smallest, 6)]), ("shared", lambda x: shared(x, smallest))):
    e = errors(score, TWO.convolved(smallest).score)
    print(f"{name:8s}: error at sigma 0.05 by distance {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}")
g = torch.Generator().manual_seed(5)
start = 6 * torch.rand(4000, 2, generator=g) - 3
x = annealed(lambda y, s: nets[round(s, 6)](y), start, g)
print(f"separate networks, annealed: left share {(x[:, 0] < 0).float().mean():.3f}")
print(f"shared network, annealed:    left share {(annealed(shared, start, g)[:, 0] < 0).float().mean():.3f}")
