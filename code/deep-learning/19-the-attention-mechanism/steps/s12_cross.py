import math

import torch
from torch import nn


def attention(q, k, v):
    """Scaled dot-product attention. q: (..., T_q, d); k: (..., T_k, d); v: (..., T_k, e)."""
    scores = torch.einsum("...td,...sd->...ts", q, k) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("...ts,...sd->...td", weights, v), weights


torch.manual_seed(0)
d = 8
decoder_side = torch.randn(1, 3, d)  # three tokens that ask
encoder_side = torch.randn(1, 5, d)  # five tokens that answer
query, key, value = (nn.Linear(d, d, bias=False) for _ in range(3))
q, k, v = query(decoder_side), key(encoder_side), value(encoder_side)

out, weights = attention(q, k, v)
print("q", tuple(q.shape), "k", tuple(k.shape), "v", tuple(v.shape))
print("weights", tuple(weights.shape), "out", tuple(out.shape))
print("row sums:", [round(r, 4) for r in weights[0].sum(1).tolist()])
