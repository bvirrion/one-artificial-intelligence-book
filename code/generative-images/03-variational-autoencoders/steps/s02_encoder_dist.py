import torch
from lab.vae import gaussian_kl


def kl_to_standard(mean, logvar):
    """KL(N(mean, exp(logvar)) || N(0, 1)) per number, in closed form."""
    return 0.5 * (mean**2 + logvar.exp() - 1 - logvar)


def kl_monte_carlo(mean, logvar, n, generator):
    """The same KL as an average of log q(z) - log p(z) over n draws of z ~ q."""
    std = (0.5 * logvar).exp()
    z = mean + std * torch.randn(n, *mean.shape, generator=generator, dtype=mean.dtype)
    log_q = -0.5 * (((z - mean) / std) ** 2 + logvar)  # the log 2 pi terms cancel
    log_p = -0.5 * z**2
    return (log_q - log_p).mean(0)


if __name__ == "__main__":
    mean = torch.tensor([0.0, 1.0, -2.0, 0.5], dtype=torch.float64)
    logvar = torch.tensor([0.0, 0.0, -1.0, -4.0], dtype=torch.float64)
    exact = kl_to_standard(mean, logvar)
    mc = kl_monte_carlo(mean, logvar, 200_000, torch.Generator().manual_seed(0))
    for name, v in (("closed form", exact), ("Monte Carlo", mc),
                    ("lab.vae.gaussian_kl", gaussian_kl(mean, logvar))):
        print(f"{name:20s}", " ".join(f"{x:7.4f}" for x in v.tolist()))
