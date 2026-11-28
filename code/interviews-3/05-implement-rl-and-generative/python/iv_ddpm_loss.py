import torch


def ddpm_loss(model, alpha_bar, x0, generator):
    """Noise-prediction loss: k uniform in 1..T, then the noise, from generator."""
    B, T = len(x0), len(alpha_bar) - 1
    k = torch.randint(1, T + 1, (B,), generator=generator)
    noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype)
    ab = alpha_bar[k].to(x0.dtype).view(-1, *[1] * (x0.ndim - 1))
    x_k = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
    out = model(x_k, k.to(torch.float32) / T)
    return ((out - noise) ** 2).reshape(B, -1).mean(1).mean()
