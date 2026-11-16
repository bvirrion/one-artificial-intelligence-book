import torch
from s01_forward import BETAS, RING, forward_chain

ALPHA_BAR = torch.cumprod(1 - BETAS, 0)  # alpha_bar_0 = 1


def q_sample(x0, k, noise):
    """x_k in one draw: sqrt(alpha_bar_k) x0 + sqrt(1 - alpha_bar_k) noise; k (B,) long."""
    a = ALPHA_BAR[k].view(-1, *[1] * (x0.dim() - 1))
    return a.sqrt() * x0.double() + (1 - a).sqrt() * noise


def q_sample_slip(x0, k, noise):
    """The same with alpha_bar where its square root belongs."""
    a = ALPHA_BAR[k].view(-1, *[1] * (x0.dim() - 1))
    return a * x0.double() + (1 - a).sqrt() * noise


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    x0 = RING.sample(20000, g)
    chain = forward_chain(x0, g)
    v0 = x0.double().var(0).mean()
    for k in (10, 100, 250, 500, 1000):
        kk = torch.full((20000,), k)
        noise = torch.randn(20000, 2, generator=g, dtype=torch.float64)
        one, slip = q_sample(x0, kk, noise), q_sample_slip(x0, kk, noise)
        theory = ALPHA_BAR[k] * v0 + 1 - ALPHA_BAR[k]
        print(f"step {k:4d}: alpha_bar {ALPHA_BAR[k]:.4f}; variance: theory {theory:.3f},"
              f" chain {chain[k].var(0).mean():.3f}, one draw {one.var(0).mean():.3f},"
              f" slip {slip.var(0).mean():.3f}")
