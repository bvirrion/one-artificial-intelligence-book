"""Mean and variance of a dropped-out value h = 1 at three rates, measured against p/(1-p)."""
import torch

h = torch.ones(1_000_000)
torch.manual_seed(0)
for p in (0.2, 0.5, 0.8):
    out = h * torch.empty_like(h).bernoulli_(1 - p) / (1 - p)
    print(f"p {p}: mean {out.mean():.4f}   variance {out.var():.4f}   p/(1-p) {p / (1 - p):.4f}")
