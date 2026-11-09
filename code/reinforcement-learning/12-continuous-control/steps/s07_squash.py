import math

import torch
from torch.nn.functional import softplus


def squash_correction(u):
    """log(1 - tanh(u)^2), in the form that stays finite for large u."""
    return 2 * (math.log(2) - u - softplus(-2 * u))


def squashed_log_prob(u, mean, std, correct=True):
    """log density of a = tanh(u) when u ~ Normal(mean, std)."""
    logp = torch.distributions.Normal(mean, std).log_prob(u)
    return logp - squash_correction(u) if correct else logp


torch.manual_seed(0)
mean, std = 0.5, 1.0
u = mean + std * torch.randn(2_000_000, dtype=torch.float64)
a = torch.tanh(u)
print("density of a = tanh(u), u ~ Normal(0.5, 1): 2,000,000 samples against the formula")
print("     a   histogram   corrected   uncorrected")
for point in (-0.9, -0.5, 0.0, 0.5, 0.9, 0.99):
    width = 0.005
    hist = ((a > point - width) & (a < point + width)).double().mean() / (2 * width)
    at = torch.atanh(torch.tensor(point, dtype=torch.float64))
    ok, raw = (squashed_log_prob(at, mean, std, c).exp() for c in (True, False))
    print(f"  {point:5.2f}  {hist:9.3f}  {ok:10.3f}  {raw:12.3f}")

print("entropy of the action, by Monte Carlo, against the Gaussian's own entropy (u ~ Normal(0, std))")
for std in (0.3, 1.0, 3.0, 10.0):
    u = std * torch.randn(1_000_000, dtype=torch.float64)
    squashed = -squashed_log_prob(u, 0.0, std).mean()
    gaussian = torch.distributions.Normal(0.0, std).entropy()
    print(f"  std {std:4.1f}: squashed {squashed:7.3f}   Gaussian {gaussian:6.3f}")

print("log(1 - tanh(u)^2) in float32: written plainly, and in the stable form")
for x in (0.5, 3.0, 10.0):
    x = torch.tensor(x)
    print(f"  u = {x:4.1f}: {torch.log(1 - torch.tanh(x) ** 2):9.4f}  {squash_correction(x):9.4f}")
