import math

import torch


def causal_attention(q, k, v):
    """Single-head causal attention; q, k, v (B, T, d)."""
    T, d = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    p = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)  # mask first
    return p @ v
