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


class DecoderLayer(nn.Module):
    """Masked self-attention, cross-attention to the encoder's output, feed-forward."""

    def __init__(self, d, heads, d_ff, norm_first=False):
        super().__init__()
        self.self_attention = MultiHeadAttention(d, heads)
        self.cross_attention = MultiHeadAttention(d, heads)
        self.feed_forward = FeedForward(d, d_ff)
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.norm_first = norm_first

    def forward(self, y, memory, causal, memory_mask=None):
        def sublayer(norm, f, y):
            return y + f(norm(y)) if self.norm_first else norm(y + f(y))

        y = sublayer(self.norms[0], lambda h: self.self_attention(h, h, h, causal)[0], y)
        cross = self.cross_attention
        y = sublayer(self.norms[1], lambda h: cross(h, memory, memory, memory_mask)[0], y)
        return sublayer(self.norms[2], self.feed_forward, y)


class Decoder(Encoder):
    """N decoder layers and a final norm."""

    def __init__(self, d, heads, d_ff, N, norm_first=False):
        super().__init__(d, heads, d_ff, 0)
        layers = [DecoderLayer(d, heads, d_ff, norm_first) for _ in range(N)]
        self.layers = nn.ModuleList(layers)

    def forward(self, y, memory, causal, memory_mask=None):
        for layer in self.layers:
            y = layer(y, memory, causal, memory_mask)
        return self.norm(y)


def count(module):
    return sum(p.numel() for p in module.parameters())


torch.manual_seed(0)
encoder, decoder = Encoder(32, 4, 128, N=2), Decoder(32, 4, 128, N=2)
memory = encoder(torch.randn(2, 7, 32))  # sources of 7 positions
causal = torch.ones(5, 5, dtype=torch.bool).tril()  # position t sees positions 0 to t
y = decoder(torch.randn(2, 5, 32), memory, causal)  # targets of 5
print(f"memory {tuple(memory.shape)}, output {tuple(y.shape)}, parameters {count(decoder)}")
paper = Decoder(512, 8, 2048, N=6)
library = nn.Transformer(batch_first=True)
print(f"the paper's decoder: {count(paper)} parameters;", end=" ")
print(f"nn.Transformer's: {count(library.decoder)}")
