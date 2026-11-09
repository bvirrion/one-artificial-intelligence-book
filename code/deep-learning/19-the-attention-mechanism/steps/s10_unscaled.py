import math

import torch
from torch import nn


def attention(q, k, v):
    """Scaled dot-product attention. q: (..., T_q, d); k: (..., T_k, d); v: (..., T_k, e)."""
    scores = torch.einsum("...td,...sd->...ts", q, k) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("...ts,...sd->...td", weights, v), weights


for d in (16, 64, 1024):
    torch.manual_seed(0)
    x = torch.randn(8, 32, d)  # unit-variance tokens, through freshly built maps
    query, key, value = (nn.Linear(d, d, bias=False) for _ in range(3))
    with torch.no_grad():
        q, k, v = query(x), key(x), value(x)
    for scale in (math.sqrt(d), 1.0):
        scores = (q @ k.transpose(-2, -1) / scale).requires_grad_()
        weights = torch.softmax(scores, dim=-1)
        (weights @ v).square().sum().backward()
        top, grad = weights.max(-1).values, scores.grad.norm(dim=-1)  # per row of scores
        stuck = grad[top > 0.99]  # rows where one key has more than 99 % of the weight
        share, in_stuck = len(stuck) / grad.numel(), stuck.median() if len(stuck) else 0
        print(f"d {d:4d} / {scale:4.1f}: sd {scores.std():5.2f}, top weight {top.mean():.2f},"
              f" stuck {share:.2f}, |grad| {grad.median():.1e}, stuck {in_stuck:.1e}")
