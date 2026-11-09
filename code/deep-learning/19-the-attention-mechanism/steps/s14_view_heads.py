import math

import torch
from torch import nn


def attention(q, k, v):
    """Scaled dot-product attention. q: (..., T_q, d); k: (..., T_k, d); v: (..., T_k, e)."""
    scores = torch.einsum("...td,...sd->...ts", q, k) / math.sqrt(q.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("...ts,...sd->...td", weights, v), weights


class MultiHead(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = (nn.Linear(d, d) for _ in range(4))

    def split(self, x):
        """(B, T, d) -> (B, heads, T, d / heads): each head gets a slice of every token."""
        B, T, d = x.shape
        return x.view(B, self.heads, T, d // self.heads)  # no transpose

    def forward(self, x):
        q, k, v = (self.split(f(x)) for f in (self.query, self.key, self.value))
        out, _ = attention(q, k, v)  # one attention per head, side by side
        B, h, T, e = out.shape
        return self.out(out.transpose(1, 2).reshape(B, T, h * e))  # heads joined again


torch.manual_seed(0)
B, T, d = 2, 5, 8
x = torch.randn(B, T, d)
for heads in (1, 2, 8):
    mine = MultiHead(d, heads)
    theirs = nn.MultiheadAttention(d, heads, batch_first=True)
    with torch.no_grad():
        maps = (mine.query, mine.key, mine.value)
        theirs.in_proj_weight.copy_(torch.cat([m.weight for m in maps]))
        theirs.in_proj_bias.copy_(torch.cat([m.bias for m in maps]))
        theirs.out_proj.weight.copy_(mine.out.weight)
        theirs.out_proj.bias.copy_(mine.out.bias)
    gap = (mine(x) - theirs(x, x, x)[0]).abs().max().item()
    count = sum(p.numel() for p in mine.parameters())
    print(f"heads {heads}: {count} parameters, against nn.MultiheadAttention {gap:.1e}")

token = torch.arange(T).float().repeat_interleave(d).view(1, T, d)  # each feature: its token
rows = MultiHead(d, 2).split(token)[0, 0, :, 0]
print("the token behind each row of head 0, with 2 heads:", rows.int().tolist())
