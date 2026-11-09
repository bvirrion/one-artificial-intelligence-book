"""The small language model of Book 5 ch. 7, for later chapters that need something to train."""
import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d, block_size):
        super().__init__()
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.d = d
        one = torch.ones(block_size, block_size, dtype=torch.bool)
        self.register_buffer("future", torch.triu(one, diagonal=1))

    def forward(self, x):
        T = x.shape[1]
        scores = self.query(x) @ self.key(x).transpose(1, 2) / self.d**0.5
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        return scores.softmax(dim=-1) @ self.value(x)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(block_size, d)
        self.attention = CausalSelfAttention(d, block_size)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):
        where = torch.arange(ids.shape[1], device=ids.device)
        return self.head(self.attention(self.token(ids) + self.position(where)))
