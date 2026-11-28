import torch


def head_scores(q, k):
    """q, k: (B, T, H, d), as a projection leaves them. Scores (B, H, Tq, Tk)
    for every head at once, scaled by 1/sqrt(d): no transpose copies, no
    loop over heads."""
    return torch.einsum("bqhd,bkhd->bhqk", q, k) / q.shape[-1] ** 0.5


def causal_attention(q, k, v):
    s = head_scores(q, k)
    T = s.shape[-1]
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), v)
