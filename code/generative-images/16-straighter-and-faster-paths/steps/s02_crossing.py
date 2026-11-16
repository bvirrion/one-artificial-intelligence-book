import torch
from lab.flowmatch import ode_sample
from s01_one_step import RING, flow


def crossings(a, b):
    """The share of pairs of segments a_i -> b_i that cross each other."""
    def side(p):  # (i, j): which side of segment i's line the point p_j lies on
        d, q = b - a, p[None, :, :] - a[:, None, :]
        return d[:, None, 0] * q[..., 1] - d[:, None, 1] * q[..., 0]
    split = side(a) * side(b) < 0  # segment i's line separates a_j from b_j
    both = split & split.T
    n = len(a)
    return float(both.triu(1).sum()) / (n * (n - 1) / 2)


def bend(path):
    """Path length over the straight distance between its two ends, minus one."""
    steps = torch.stack(path)
    length = (steps[1:] - steps[:-1]).norm(dim=-1).sum(0)
    return float((length / (steps[-1] - steps[0]).norm(dim=-1)).mean()) - 1


if __name__ == "__main__":
    g = torch.Generator().manual_seed(3)
    noise, x0 = torch.randn(400, 2, generator=g), RING.sample(400, g)
    print(f"independent pairs: {crossings(noise, x0):.3f} of segment pairs cross")
    x, path = ode_sample(flow(), (400, 2), g, 100, x_init=noise, return_path=True)
    print(f"flow's pairs:      {crossings(noise, x):.3f} of segment pairs cross")
    print(f"flow's paths: {bend(path):.3f} longer than their chords, on average")
