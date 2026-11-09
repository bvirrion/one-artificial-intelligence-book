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
        w = scores.softmax(dim=-1)
        return w @ self.value(x)


torch.manual_seed(0)
attention = CausalSelfAttention(d=8, block_size=32)
x = torch.randn(2, 6, 8)
print("in: ", x.shape)
print("out:", attention(x).shape)
