import torch
import torch.nn.functional as F
from lab.checks import assert_causal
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


class TimeNorm(nn.Module):
    """The bug: normalise each feature over the positions of the window, not each position over its features."""

    def __init__(self, block_size):
        super().__init__()
        self.norm = nn.LayerNorm(block_size)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, d, heads, block_size):
        super().__init__()
        self.norm1 = TimeNorm(block_size)
        self.attention = CausalSelfAttention(d, heads, block_size)
        self.norm2 = TimeNorm(block_size)
        self.feed_forward = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d, heads, layers, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(block_size, d)
        self.blocks = nn.ModuleList(Block(d, heads, block_size) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):
        where = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(where)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


@torch.no_grad()
def all_val(model, tokens):
    """The loss on all of validation, cut into windows of 33 tokens: 32 to read, each predicting the next."""
    _, val = split(tokens)
    x = val[: len(val) // 33 * 33].view(-1, 33)
    return F.cross_entropy(model(x[:, :32]).reshape(-1, 512), x[:, 1:].reshape(-1)).item()


tok, tokens = load_sample()
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
train(model, tokens, log_every=3000)
print(f"all of validation {all_val(model, tokens):.3f}")
assert_causal(model, tok.vocab_size, length=32)
