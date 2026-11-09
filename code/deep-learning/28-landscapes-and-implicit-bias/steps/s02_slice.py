import torch
from s01_path import f, mlp, train


def direction(model, theta, seed):
    """A random direction scaled filter by filter: each row of a weight matrix, the weights
    into one unit, gets the norm of the same row of theta. Biases get no direction."""
    g = torch.Generator().manual_seed(seed)
    d, i = torch.zeros_like(theta), 0
    for p in model.parameters():
        if p.dim() == 2:
            rows = torch.randn(p.shape, generator=g)
            here = theta[i:i + p.numel()].view_as(p)
            rows = rows * (here.norm(dim=1) / rows.norm(dim=1))[:, None]
            d[i:i + p.numel()] = rows.flatten()
        i += p.numel()
    return d


def grid(model, theta, d1, d2, size=21, reach=1.0):
    """The loss at theta + a d1 + b d2 for a, b on a size x size grid in [-reach, reach]."""
    steps = torch.linspace(-reach, reach, size).tolist()
    return steps, [[f(model, theta + a * d1 + b * d2).item() for b in steps] for a in steps]


if __name__ == "__main__":
    model = mlp()
    end = train(model)
    d1, d2 = direction(model, end, seed=1), direction(model, end, seed=2)
    print(f"|d1| / |theta| = {d1.norm() / end.norm():.3f}, d1.d2 / (|d1||d2|) = "
          f"{d1 @ d2 / (d1.norm() * d2.norm()):.3f}")
    steps, losses = grid(model, end, d1, d2)
    low = min((v, a, b) for a, row in zip(steps, losses, strict=True)
              for b, v in zip(steps, row, strict=True))
    print(f"loss at the centre {losses[10][10]:.4f}; lowest on the grid {low[0]:.4f} at "
          f"({low[1] + 0:.1f}, {low[2] + 0:.1f}); highest {max(map(max, losses)):.4f}")
    for k in (0, 5, 15, 20):
        print(f"a = {steps[k]:4.1f}: loss {losses[k][10]:.4f};   b = {steps[k]:4.1f}: "
              f"loss {losses[10][k]:.4f}")
