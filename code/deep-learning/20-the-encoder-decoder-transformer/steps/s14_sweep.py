import math
import time

import torch
from lab.attention import MultiHeadAttention
from lab.toylang import PAD, SOURCE_VOCAB, START, TARGET_VOCAB, encode, make_pairs
from torch import nn
from torch.nn import functional as F

LENGTH = 19  # 15 source words or 17 target words at most, with <s> and </s>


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


class Transformer(nn.Module):
    """Word vectors and learned positions, encoder, decoder, and a score per target word."""

    def __init__(self, d=32, heads=4, d_ff=128, N=2, norm_first=False):
        super().__init__()
        self.d = d
        self.source_embed = nn.Embedding(len(SOURCE_VOCAB), d)
        self.target_embed = nn.Embedding(len(TARGET_VOCAB), d)
        self.position = nn.Embedding(LENGTH, d)  # a learned vector per position, both sides
        self.encoder = Encoder(d, heads, d_ff, N, norm_first)
        self.decoder = Decoder(d, heads, d_ff, N, norm_first)
        self.head = nn.Linear(d, len(TARGET_VOCAB))

    def embed(self, table, ids):
        return table(ids) * math.sqrt(self.d) + self.position(torch.arange(ids.shape[1]))

    def encode(self, source):
        mask = (source != PAD)[:, None, None, :]  # (B, 1, 1, S): no query attends to a pad
        return self.encoder(self.embed(self.source_embed, source), mask), mask

    def decode(self, target_in, memory, memory_mask, causal=True):
        T = target_in.shape[1]
        allowed = torch.ones(T, T, dtype=torch.bool)
        allowed = allowed.tril() if causal else allowed
        y = self.embed(self.target_embed, target_in)
        return self.head(self.decoder(y, memory, allowed, memory_mask))

    def forward(self, source, target_in):
        return self.decode(target_in, *self.encode(source))


def tensors(pairs):
    """Source and target ids, padded to LENGTH."""
    source = torch.tensor([encode(s, SOURCE_VOCAB, LENGTH) for s, _ in pairs])
    target = torch.tensor([encode(t, TARGET_VOCAB, LENGTH) for _, t in pairs])
    return source, target


def paper_rate(step, d=32, warmup=400):
    """The paper's rate: up in a straight line for warmup steps, then down as 1/sqrt(step)."""
    step += 1  # LambdaLR counts from 0
    return d**-0.5 * min(step**-0.5, step * warmup**-1.5)


def greedy(model, source):
    """Free-running: each step reads the model's own earlier words and keeps the top score."""
    memory, memory_mask = model.encode(source)
    out = torch.full((len(source), 1), START)
    for _ in range(LENGTH - 1):
        best = model.decode(out, memory, memory_mask)[:, -1].argmax(-1)
        out = torch.cat([out, best[:, None]], dim=1)
    return out


def evaluate(model, source, target):
    """Token accuracy with teacher forcing; token and sentence accuracy running free."""
    real = target[:, 1:] != PAD
    with torch.no_grad():
        forced = model(source, target[:, :-1]).argmax(-1) == target[:, 1:]
        free = greedy(model, source)[:, 1:] == target[:, 1:]
    p = (forced & real).sum() / real.sum()
    sentences = (free | ~real).all(1).float().mean()  # every word right, </s> included
    return p, (free & real).sum() / real.sum(), sentences, (p ** real.sum(1)).mean()


pairs = make_pairs(21_000, seed=0, max_words=15)
train, test = tensors(pairs[:20_000]), tensors(pairs[20_000:])


def run(d, N, steps=600):
    """Train one size as above: its parameters, seconds, and the evaluation at the end."""
    torch.manual_seed(0)
    model = Transformer(d=d, heads=4, d_ff=4 * d, N=N)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: paper_rate(step, d))
    g = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for _ in range(steps):
        batch = torch.randint(20_000, (64,), generator=g)
        source, target = train[0][batch], train[1][batch]
        logits = model(source, target[:, :-1])
        words = target[:, 1:].reshape(-1)
        loss = F.cross_entropy(logits.reshape(-1, len(TARGET_VOCAB)), words, ignore_index=PAD,
                               label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    seconds = time.perf_counter() - start
    return sum(p.numel() for p in model.parameters()), seconds, evaluate(model, *test)


for d, N in ((16, 1), (16, 2), (32, 1), (32, 2), (64, 2), (64, 4)):
    count, seconds, (forced, free, sentences, _) = run(d, N)
    print(f"d {d:2d}, N {N}: {count:6d} parameters, {seconds:4.1f} s on this laptop;"
          f" tokens {forced:.3f}, sentences {sentences:.3f}")
