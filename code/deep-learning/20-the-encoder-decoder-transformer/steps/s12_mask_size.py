import math
import warnings

import torch
from lab.attention import MultiHeadAttention
from lab.toylang import PAD, SOURCE_VOCAB, TARGET_VOCAB, encode, make_pairs
from torch import nn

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


def copy_attention(theirs, ours):
    """nn.MultiheadAttention keeps the query, key and value maps stacked in one matrix."""
    with torch.no_grad():
        maps = (ours.query, ours.key, ours.value)
        theirs.in_proj_weight.copy_(torch.cat([m.weight for m in maps]))
        theirs.in_proj_bias.copy_(torch.cat([m.bias for m in maps]))
    theirs.out_proj.load_state_dict(ours.out.state_dict())


def to_library(model, norm_first):
    """nn.Transformer holding our encoder's and decoder's weights."""
    library = nn.Transformer(32, 4, 2, 2, 128, dropout=0.0, batch_first=True,
                             norm_first=norm_first)
    for theirs, ours in zip(library.encoder.layers, model.encoder.layers, strict=True):
        copy_attention(theirs.self_attn, ours.attention)
        theirs.norm1.load_state_dict(ours.norm1.state_dict())
        theirs.norm2.load_state_dict(ours.norm2.state_dict())
    for theirs, ours in zip(library.decoder.layers, model.decoder.layers, strict=True):
        copy_attention(theirs.self_attn, ours.self_attention)
        copy_attention(theirs.multihead_attn, ours.cross_attention)
        norms = (theirs.norm1, theirs.norm2, theirs.norm3)
        for norm, our_norm in zip(norms, ours.norms, strict=True):
            norm.load_state_dict(our_norm.state_dict())
    for theirs, ours in zip([*library.encoder.layers, *library.decoder.layers],
                            [*model.encoder.layers, *model.decoder.layers], strict=True):
        theirs.linear1.load_state_dict(ours.feed_forward.inner.state_dict())
        theirs.linear2.load_state_dict(ours.feed_forward.outer.state_dict())
    library.encoder.norm.load_state_dict(model.encoder.norm.state_dict())
    library.decoder.norm.load_state_dict(model.decoder.norm.state_dict())
    return library


warnings.filterwarnings("ignore", message="enable_nested_tensor")  # a hint about a fast path
pairs = make_pairs(8, seed=1, max_words=15)
source = torch.tensor([encode(s, SOURCE_VOCAB, LENGTH) for s, _ in pairs])
target_in = torch.tensor([encode(t, TARGET_VOCAB, LENGTH) for _, t in pairs])[:, :-1]
pad = source == PAD  # nn.Transformer's padding masks: True where a key is IGNORED
pads = dict(src_key_padding_mask=pad, memory_key_padding_mask=pad)
allowed = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()  # for the target, not its input
for norm_first in (False, True):
    torch.manual_seed(0)
    model = Transformer(norm_first=norm_first)
    library = to_library(model, norm_first)
    x, y = model.embed(model.source_embed, source), model.embed(model.target_embed, target_in)
    memory, memory_mask = model.encode(source)
    with torch.no_grad():
        theirs = library(x, y, tgt_mask=~allowed, **pads)
        ours = model.decoder(y, memory, allowed, memory_mask)
        inverted = library(x, y, tgt_mask=allowed, **pads)
    gap, wrong = (ours - theirs).abs().max(), (ours - inverted).abs().max()
    print(f"norm_first={norm_first}: from nn.Transformer {gap:.1e};", end=" ")
    print(f"our mask (True = allowed) passed as is {wrong:.1e}")
