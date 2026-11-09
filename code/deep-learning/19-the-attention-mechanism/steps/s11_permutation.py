import math

import torch
from torch import nn


def attention(q, k, v):
    """Scaled dot-product attention. q: (..., T_q, d); k: (..., T_k, d); v: (..., T_k, e)."""
    scores = torch.einsum("...td,...sd->...ts", q, k) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("...ts,...sd->...td", weights, v), weights


torch.manual_seed(0)
B, T, d = 2, 5, 8
x = torch.randn(B, T, d)  # a batch of two sequences of five tokens
query, key, value = (nn.Linear(d, d, bias=False) for _ in range(3))
q, k, v = query(x), key(x), value(x)

out, weights = attention(q, k, v)
order = torch.tensor([3, 0, 4, 1, 2])  # shuffle the tokens
x2 = x[:, order]
out2, _ = attention(query(x2), key(x2), value(x2))
print(f"against the outputs, shuffled the same way: {(out2 - out[:, order]).abs().max():.1e}")
print(f"against the outputs in their old places:    {(out2 - out).abs().max():.1e}")
