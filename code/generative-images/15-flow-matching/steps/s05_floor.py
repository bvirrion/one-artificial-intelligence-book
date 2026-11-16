import torch
from s04_cfm import RING, trained

MEANS, SD = RING.means, float(RING.stds[0])  # eight components of sd 0.1, equal weights


def marginal_velocity(x, t):
    """E[noise - x0 | x_t = x] for the ring, exactly: per component, x_t is Gaussian with
    mean (1 - t) mu and variance (1 - t)^2 SD^2 + t^2; both posterior means are linear."""
    x, t = x.double()[:, None, :], t.double()[:, None, None]
    m, var = (1 - t) * MEANS[None], (1 - t) ** 2 * SD ** 2 + t ** 2
    r = torch.softmax(-((x - m) ** 2).sum(-1, keepdim=True) / (2 * var), dim=1)
    noise, x0 = t * (x - m) / var, MEANS[None] + (1 - t) * SD ** 2 * (x - m) / var
    return (r * (noise - x0)).sum(1)


def batch(n, seed):
    g = torch.Generator().manual_seed(seed)
    x0, t = RING.sample(n, g), torch.rand(n, generator=g)
    noise = torch.randn(n, 2, generator=g)
    return (1 - t[:, None]) * x0 + t[:, None] * noise, t, noise - x0


if __name__ == "__main__":
    xt, t, v = batch(200000, 9)
    star = marginal_velocity(xt, t)
    floor = float(((v - star) ** 2).mean())
    print(f"floor, E|v - E[v | x_t]|^2 per coordinate: {floor:.4f}")
    zero = float((v ** 2).mean())
    print(f"a perfect field's loss is the floor; a zero field's is {zero:.4f}")
    for width in (32, 128, 512):
        model, losses = trained(width=width)
        with torch.no_grad():
            loss = float(((model(xt, t) - v) ** 2).mean())
        print(f"width {width:3d}: last training loss {losses[-1]:.4f},"
              f" on this batch {loss:.4f}, above the floor {loss - floor:.4f}")
