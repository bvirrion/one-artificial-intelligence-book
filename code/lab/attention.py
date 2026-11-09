"""Attention as Book 3 chapter 19 teaches it.

Masks follow torch.nn.functional.scaled_dot_product_attention: True where a query MAY attend
to a key. nn.MultiheadAttention's key_padding_mask is the opposite: True there means "ignore".
"""
import math

import torch
from torch import nn


def scaled_dot_product(q, k, v, mask=None):
    """softmax(q k^T / sqrt(d)) v over the last two axes; returns (output, weights).

    q: (..., T_q, d), k: (..., T_k, d), v: (..., T_k, e). mask: boolean, broadcastable to
    (..., T_q, T_k), True where attention is allowed. A query with no allowed key gets NaN.
    """
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """h heads of width d / h on slices of the query, key and value maps, joined by one map.

    With the same weights it equals nn.MultiheadAttention(d, heads, batch_first=True).
    """

    def __init__(self, d, heads):
        super().__init__()
        if d % heads:
            raise ValueError(f"width {d} is not a multiple of {heads} heads")
        self.heads = heads
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def split(self, x):
        """(B, T, d) -> (B, heads, T, d / heads): each head gets a slice of every token."""
        B, T, d = x.shape
        return x.view(B, T, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        """q: (B, T_q, d); k, v: (B, T_k, d); mask broadcastable to (B, heads, T_q, T_k).

        Returns the output (B, T_q, d) and the weights (B, heads, T_q, T_k).
        """
        q = self.split(self.query(q))
        k, v = self.split(self.key(k)), self.split(self.value(v))
        out, weights = scaled_dot_product(q, k, v, mask)
        B, h, T, e = out.shape
        return self.out(out.transpose(1, 2).reshape(B, T, h * e)), weights
