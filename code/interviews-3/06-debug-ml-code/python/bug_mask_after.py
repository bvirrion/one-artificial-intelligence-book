import math

import torch


def causal_attention(q, k, v):
    """Single-head causal attention; q, k, v (B, T, d)."""
    T, d = q.shape[-2], q.shape[-1]
    p = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d), dim=-1)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    p = p.masked_fill(future, 0.0)
    return p @ v
