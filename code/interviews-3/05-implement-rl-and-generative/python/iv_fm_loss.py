import torch


def fm_loss(velocity, x0, generator):
    """Flow matching on x_t = (1 - t) x0 + t noise: t, then noise, from generator.
    The target is the path's velocity, noise - x0."""
    B = len(x0)
    t = torch.rand(B, generator=generator)
    noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    tt = t.to(x0.dtype).view(-1, *[1] * (x0.ndim - 1))
    x_t = (1 - tt) * x0 + tt * noise
    return ((velocity(x_t, t) - (noise - x0)) ** 2).reshape(B, -1).mean(1).mean()
