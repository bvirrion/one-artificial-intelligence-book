import torch
from lab.data import load_sample
from lab.trainer import split, train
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
        self.w = scores.softmax(dim=-1)
        return self.w @ self.value(x)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(block_size, d)
        self.attention = CausalSelfAttention(d, block_size)
        self.feed_forward = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):
        where = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(where)
        x = x + self.attention(x)
        x = x + self.feed_forward(x)
        return self.head(x)


@torch.no_grad()
def own_weight(model, tokens):
    """Mean attention weight of each position on itself, over 256 validation windows, position 0 left out."""
    _, val = split(tokens)
    model(torch.stack([val[i : i + 32] for i in range(0, 32 * 256, 32)]))
    return model.attention.w.diagonal(dim1=-2, dim2=-1)[..., 1:].mean().item()


tok, tokens = load_sample()
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=64, block_size=32)
print(f"{sum(p.numel() for p in model.parameters())} parameters")
train(model, tokens, log_every=3000)
print(f"weight on its own token: {own_weight(model, tokens):.3f}")
