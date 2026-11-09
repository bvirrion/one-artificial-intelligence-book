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


def count(module):
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
layer = EncoderLayer(32, 4, 128)
x = 3.0 * torch.randn(2, 5, 32) + 1.0
y = layer(x)
print(f"input {tuple(x.shape)}, output {tuple(y.shape)}, parameters {count(layer)}")
print(f"input: mean {x.mean():.2f}, spread {x.std():.2f};", end=" ")
print(f"output: mean {y.mean():.2f}, spread {y.std():.2f}")
first = EncoderLayer(32, 4, 128, norm_first=True)
print(f"normalising first: output spread {first(x).std():.2f}")
