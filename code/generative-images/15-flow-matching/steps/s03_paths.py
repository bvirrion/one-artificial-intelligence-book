import torch
from lab.toy2d import mixture

RING = mixture("ring8")


def path(x0, noise, t):
    """The straight conditional path from a data point (t = 0) to a noise point (t = 1), and
    its velocity, the same at every t."""
    t = t[:, None]
    return (1 - t) * x0 + t * noise, noise - x0


def crossings(a, b):
    """How many pairs of segments a[i] -> b[i] cross, by the signs of 2 x 2 determinants."""
    def side(p, q, r):  # the sign of the turn p -> q -> r, for every pair (i, j)
        return torch.sign((q - p)[:, None, 0] * (r[None, :, 1] - p[:, None, 1])
                          - (q - p)[:, None, 1] * (r[None, :, 0] - p[:, None, 0]))
    cross = (side(a, b, a) != side(a, b, b)) & (side(a, b, a).T != side(a, b, b).T)
    return int(cross.triu(1).sum())


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    x0, noise = RING.sample(2000, g), torch.randn(2000, 2, generator=g)
    n = 1000
    print(f"{crossings(x0[:n], noise[:n])} of {n * (n - 1) // 2} pairs of paths cross")
    t = torch.full((2000,), 0.5)
    xt, v = path(x0, noise, t)
    near = (xt.norm(dim=1) < 0.15).nonzero().flatten()
    print(f"{len(near)} paths pass within 0.15 of the origin at t = 0.5; their velocities:")
    for i in near[:4].tolist():
        print(f"  from data {x0[i].numpy().round(2)}: velocity {v[i].numpy().round(2)}")
    print(f"  mean velocity {v[near].mean(0).numpy().round(2)},"
          f" sd {float(v[near].std(0).mean()):.2f} per axis")
