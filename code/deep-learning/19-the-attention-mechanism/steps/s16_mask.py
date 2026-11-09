import torch
from lab.attention import MultiHeadAttention
from torch import nn

PAD = 0  # id 0 is padding; its embedding is the zero vector
torch.manual_seed(0)
d = 16
embed = nn.Embedding(20, d, padding_idx=PAD)
attention = MultiHeadAttention(d, heads=4)
sentences = [[5, 3, 9], [7, 2, 8, 4, 6]]


def outputs(length):
    """Both sentences padded to length; the outputs at their real tokens only."""
    ids = torch.tensor([s + [PAD] * (length - len(s)) for s in sentences])
    x = embed(ids)
    mask = (ids != PAD)[:, None, None, :]  # (B, 1, 1, T): True on real keys
    out, _ = attention(x, x, x, mask)
    return [out[i, : len(s)] for i, s in enumerate(sentences)]


with torch.no_grad():
    short = outputs(5)
    for length in (6, 8, 20):
        longer = outputs(length)
        gap = max((a - b).abs().max().item() for a, b in zip(short, longer, strict=True))
        print(f"padded to {length:2d} instead of 5: real tokens' outputs move by {gap:.1e}")
