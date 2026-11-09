import torch
from lab.attention import MultiHeadAttention
from torch import nn


class FeedForward(nn.Module):
    """Two linear maps with a ReLU between them, applied to every position on its own."""

    def __init__(self, d, d_ff):
        super().__init__()
        self.inner = nn.Linear(d, d_ff)
        self.outer = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.outer(torch.relu(self.inner(x)))


class EncoderLayer(nn.Module):
    """Self-attention, then the feed-forward layer; each added to its input and normalised."""

    def __init__(self, d, heads, d_ff, norm_first=False):
        super().__init__()
        self.attention = MultiHeadAttention(d, heads)
        self.feed_forward = FeedForward(d, d_ff)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.norm_first = norm_first  # the paper normalises after the sum

    def forward(self, x, mask=None):
        if self.norm_first:
            h = self.norm1(x)
            x = x + self.attention(h, h, h, mask)[0]
            return x + self.feed_forward(self.norm2(x))
        x = self.norm1(x + self.attention(x, x, x, mask)[0])
        return self.norm2(x + self.feed_forward(x))


class Encoder(nn.Module):
    """N encoder layers, then one more norm: nn.Transformer adds it in both norm orders."""

    def __init__(self, d, heads, d_ff, N, norm_first=False):
        super().__init__()
        layers = [EncoderLayer(d, heads, d_ff, norm_first) for _ in range(N)]
        self.layers = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


def count(module):
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
encoder = Encoder(32, 4, 128, N=2)
x = torch.randn(2, 5, 32)
y = encoder(x)
assert y.shape == x.shape, (x.shape, y.shape)
print(f"input {tuple(x.shape)}, output {tuple(y.shape)}, parameters {count(encoder)}")
paper = Encoder(512, 8, 2048, N=6)
print(f"the paper's encoder, N 6 and d 512: {count(paper)} parameters")
library = nn.Transformer(batch_first=True)  # the other arguments at their defaults
print(f"nn.Transformer's encoder: {count(library.encoder)} parameters")
