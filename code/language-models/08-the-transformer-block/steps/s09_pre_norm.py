import torch
from lab.data import load_sample
from lab.trainer import split, train
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d, heads, block_size):
        super().__init__()
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.heads, self.head_d = heads, d // heads
        one = torch.ones(block_size, block_size, dtype=torch.bool)
        self.register_buffer("future", torch.triu(one, diagonal=1))

    def split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.heads, self.head_d).transpose(1, 2)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        scores = q @ k.transpose(-2, -1) / self.head_d**0.5
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        self.w = scores.softmax(dim=-1)
        mixed = self.w @ v
        return self.out(mixed.transpose(1, 2).reshape(B, T, d))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d, heads, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(block_size, d)
        self.attention = CausalSelfAttention(d, heads, block_size)
        self.feed_forward = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.norm1, self.norm2, self.norm = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):
        where = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(where)
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return self.head(self.norm(x))


@torch.no_grad()
def own_weight(model, tokens):
    """Mean attention weight of each position on itself, over 256 validation windows, position 0 left out."""
    _, val = split(tokens)
    model(torch.stack([val[i : i + 32] for i in range(0, 32 * 256, 32)]))
    return model.attention.w.diagonal(dim1=-2, dim2=-1)[..., 1:].mean().item()


tok, tokens = load_sample()
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=64, heads=2, block_size=32)
train(model, tokens, log_every=3000)
print(f"weight on its own token: {own_weight(model, tokens):.3f}")
