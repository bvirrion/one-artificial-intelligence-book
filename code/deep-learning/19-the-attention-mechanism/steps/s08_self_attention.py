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
print("q", tuple(q.shape), "weights", tuple(weights.shape), "out", tuple(out.shape))
gap = (out - torch.nn.functional.scaled_dot_product_attention(q, k, v)).abs().max().item()
print(f"against F.scaled_dot_product_attention: {gap:.1e}")
