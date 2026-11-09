"""Exercise 7: rotated keys can be cached. Each key is turned once, at its own position, and never again."""
import torch
from lab.gpt import GPTConfig
from positions import RopeAttention, rotate

torch.manual_seed(0)
cfg = GPTConfig(16, d=64, heads=2, layers=1, block_size=32)
attention = RopeAttention(cfg)
x = torch.randn(1, 20, 64)
with torch.no_grad():
    full = attention(x)[0, -1]
    keys, values = [], []
    for t in range(20):
        step = x[:, t : t + 1]
        q = rotate(attention.split(attention.query(step)), attention.angles[t : t + 1])
        keys.append(rotate(attention.split(attention.key(step)), attention.angles[t : t + 1]))
        values.append(attention.split(attention.value(step)))
    k, v = torch.cat(keys, dim=2), torch.cat(values, dim=2)
    w = (q @ k.transpose(-2, -1) / attention.head_d**0.5).softmax(dim=-1)
    cached = attention.out((w @ v).transpose(1, 2).reshape(1, 1, 64))[0, 0]
print(f"largest difference, cache against full pass: {(full - cached).abs().max().item():.1e}")
print(f"keys cached: {k.shape[2]}, each turned once")
