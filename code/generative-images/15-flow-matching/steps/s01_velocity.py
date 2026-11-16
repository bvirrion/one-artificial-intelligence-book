import torch

M0, S0 = torch.tensor([2.0, 1.0], dtype=torch.float64), 0.3  # the target: N(M0, S0^2 I)


def mean(t):  # the path's mean and sd: N(0, I) at t = 1, the target at t = 0
    return (1 - t) * M0


def sd(t):
    return (1 - t) * S0 + t


def velocity(x, t):
    """Where a point at x moves as t grows: the mean's speed plus the stretch about it."""
    return -M0 + (1 - S0) / sd(t) * (x - mean(t))


def density(x, t):
    var = sd(t) ** 2
    return torch.exp(-((x - mean(t)) ** 2).sum(-1) / (2 * var)) / (2 * torch.pi * var)


if __name__ == "__main__":
    x = torch.randn(20000, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    steps = 100
    for i in range(steps):  # Euler from t = 1 down to t = 0
        t = 1 - i / steps
        x = x - velocity(x, t) / steps
        if i + 1 in (50, 100):
            t = 1 - (i + 1) / steps
            m, s = x.mean(0).numpy().round(3), float(x.std(0).mean())  # sd: over both axes
            print(f"t = {t:.1f}: mean {m} (path {mean(t).numpy()}),", end=" ")
            print(f"sd {s:.3f} (path {sd(t)})")
    p = torch.tensor([[1.0, 0.5], [0.0, 0.0], [2.5, 1.5]], dtype=torch.float64)
    p.requires_grad_()
    t, h = 0.4, 1e-5
    dpdt = (density(p, t + h) - density(p, t - h)) / (2 * h)
    flux = density(p, t)[:, None] * velocity(p, t)
    grads = [torch.autograd.grad(flux[:, j].sum(), p, retain_graph=True)[0] for j in range(2)]
    residual = (dpdt + grads[0][:, 0] + grads[1][:, 1]).detach()
    print(f"continuity at three points: largest |dp/dt + div(p v)|"
          f" {residual.abs().max():.1e}, largest p {float(density(p, t).detach().max()):.3f}")
