import torch


def linear_alpha_bar(T, beta_1=1e-4, beta_T=0.02):
    """alpha_bar[k] for k = 0..T, with alpha_bar[0] = 1."""
    betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)])


def q_sample(alpha_bar, x0, k, noise):
    """x_k = sqrt(alpha_bar_k) x0 + sqrt(1 - alpha_bar_k) noise; k is (B,) long."""
    ab = alpha_bar[k].to(x0.dtype).view(-1, *[1] * (x0.ndim - 1))
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise
