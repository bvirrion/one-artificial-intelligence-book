import torch
from lab.gpt import GPT, GPTConfig
from lab.gpt import Block as LabBlock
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


class Block(nn.Module):
    def __init__(self, d, heads, block_size):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attention = CausalSelfAttention(d, heads, block_size)
        self.norm2 = nn.LayerNorm(d)
        self.feed_forward = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


torch.manual_seed(0)
ours = Block(d=64, heads=2, block_size=32)
cfg = GPTConfig(vocab_size=512, d=64, heads=2, layers=2, block_size=32)
lab = LabBlock(cfg)
print(lab.load_state_dict(ours.state_dict(), strict=False))
x = torch.randn(4, 32, 64)
print(f"largest difference: {(ours(x) - lab(x)).abs().max().item():.1e}")
print(f"the lab's GPT at d = 64, h = 2, N = 2: {sum(p.numel() for p in GPT(cfg).parameters())} parameters")
