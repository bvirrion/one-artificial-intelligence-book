import torch
from lab.toy2d import mixture

RING = mixture("ring8")  # eight Gaussians of spread 0.1 on a circle of radius 2


def nearest(x):
    """Distance from each point to the nearest cluster centre."""
    return torch.cdist(x.double(), RING.means).min(1).values


if __name__ == "__main__":
    for point in ((2.0, 0.0), (2.1, 0.0), (2.5, 0.0), (1.0, 0.0), (0.0, 0.0), (1.85, 0.77)):
        x = torch.tensor([point])
        s = RING.score(x)[0]
        print(f"x = ({point[0]:5.2f}, {point[1]:5.2f}): score ({s[0]:9.3f}, {s[1]:9.3f}),"
              f" |score| {s.norm():8.3f}, nearest centre {nearest(x).item():.2f} away")
    x = torch.tensor([[2.5, 0.3]], requires_grad=True)
    for c in (1.0, 5.0):  # log(c p) has the same gradient as log p
        log_cp = RING.log_density(x) + torch.log(torch.tensor(c))
        g = torch.autograd.grad(log_cp.sum(), x)[0]
        print(f"gradient of log({c:.0f} p) at (2.5, 0.3): ({g[0, 0]:.4f}, {g[0, 1]:.4f})")
    xs = torch.linspace(-3, 3, 301)
    grid = torch.stack(torch.meshgrid(xs, xs, indexing="xy"), -1).reshape(-1, 2)
    p = RING.log_density(grid).exp()
    print(f"share of the square [-3, 3]^2 where p < 1e-3 of its peak:"
          f" {(p < 1e-3 * p.max()).float().mean():.3f}")
