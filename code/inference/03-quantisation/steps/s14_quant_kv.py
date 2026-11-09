import torch.nn.functional as F
from lab import kv
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.quant import fake_quantise

model, tok = base_model()
val = load_corpus("base").val[:65_537]
plain_attend = kv.attend


def stored(t, bits):
    """Keys or values (B, h, n, d_h) as the cache would hand them back: one scale per head and position."""
    return t if bits >= 32 else fake_quantise(t.reshape(-1, t.shape[-1]), bits, axis=0).view(t.shape)


def cached_loss(bits):
    """Held-out loss with every cached key and value stored at bits bits, one prefill of 128 per window."""
    def attend(attention, x, cache, layer):  # lab.kv.attend, with the two stores rounded
        B, n, d = x.shape
        start, end = cache.position, cache.position + n
        q = attention.split(attention.query(x))
        cache.keys[layer, :, :, start:end] = stored(attention.split(attention.key(x)), bits)
        cache.values[layer, :, :, start:end] = stored(attention.split(attention.value(x)), bits)
        k, v = cache.keys[layer, :, :, :end], cache.values[layer, :, :, :end]
        scores = (q @ k.transpose(-2, -1) / attention.head_d**0.5).masked_fill(attention.future[start:end, :end],
                                                                               float("-inf"))
        return attention.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, n, d))
    kv.attend = attend  # forward_cached looks attend up by name at every call
    windows = val[: 512 * 128 + 1]
    x, y = windows[:-1].view(512, 128), windows[1:].view(512, 128)
    total = 0.0
    for i in range(0, 512, 32):
        logits = kv.forward_cached(model, x[i:i + 32], kv.KVCache(model.cfg, batch_size=32))
        total += F.cross_entropy(logits.flatten(0, 1), y[i:i + 32].flatten(), reduction="sum").item()
    kv.attend = plain_attend
    return total / y.numel()


d, heads, layers = model.cfg.d, model.cfg.heads, model.cfg.layers
print("bits  loss    bytes per token")
for bits in (32, 8, 6, 4, 3):
    size = 2 * layers * d * 4 if bits >= 32 else 2 * layers * (d * bits // 8 + heads * 4)
    print(f"{bits:4d}  {cached_loss(bits):.4f}  {size:,}")
