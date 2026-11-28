import math

import torch


def causal_attention(q, k, v):
    """Single-head causal attention; q, k, v (B, T, d)."""
    T, d = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    hidden = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=0)
    scores = scores.masked_fill(hidden, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v
