import torch


def reparameterise(mean, logvar, generator):
    eps = torch.randn(mean.shape, generator=generator, dtype=mean.dtype)
    return mean + torch.exp(0.5 * logvar) * eps  # sigma = exp(logvar / 2)


def gaussian_kl(mean, logvar):
    """KL(N(mean, exp(logvar)) || N(0, 1)) per example, summed over latents."""
    return 0.5 * (mean ** 2 + logvar.exp() - 1.0 - logvar).sum(-1)
