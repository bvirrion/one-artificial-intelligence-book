"""Exercise 6: how fast the soft lookup's gradient dies as the scores grow."""
import torch

torch.manual_seed(0)
T = 32
keys, values = torch.randn(T, 64), torch.randn(T)
base = torch.randn(64)
base = base / base.norm()
for size in (1, 4, 16, 64, 256):
    query = (size * base).requires_grad_()
    weights = torch.softmax(keys @ query, dim=0)
    (weights @ values).backward()
    print(f"|query| {size:4d}: largest weight {weights.max().item():.3f}, |gradient| {query.grad.norm().item():.1e}")
