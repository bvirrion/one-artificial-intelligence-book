"""Exercise 3: the two mask conventions, and a query with no key left."""
import torch
from lab.attention import scaled_dot_product
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
q, k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 5, 4), torch.randn(1, 1, 5, 4)
real = torch.tensor([True, True, True, False, False])  # the last two keys are padding
ours, _ = scaled_dot_product(q, k, v, real[None])
sdpa = F.scaled_dot_product_attention(q, k, v, attn_mask=real[None])
print(f"lab and F.scaled_dot_product_attention, same mask: {(ours - sdpa).abs().max():.1e}")
wrong = F.scaled_dot_product_attention(q, k, v, attn_mask=~real[None])  # nn.MultiheadAttention's convention
print(f"the same call with the mask inverted: {(ours - wrong).abs().max():.1e}")
layer = nn.MultiheadAttention(4, 1, batch_first=True)
x = torch.randn(1, 5, 4)
right_way = layer(x, x, x, key_padding_mask=~real[None])[0]
wrong_way = layer(x, x, x, key_padding_mask=real[None])[0]
print(f"nn.MultiheadAttention with True = padding against True = real: {(right_way - wrong_way).abs().max():.1e}")
none = torch.zeros(5, dtype=torch.bool)
out, weights = scaled_dot_product(q, k, v, none[None])
print("every key masked: weights", weights[0, 0, 0].tolist(), "output", out[0, 0, 0].tolist())
