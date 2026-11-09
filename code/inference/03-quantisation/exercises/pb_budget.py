"""Weekend problem: a mixed assignment, feed-forward matrices at 4 bits per row and every other matrix at 5."""
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantised_copy

model, tok = base_model()
val = load_corpus("base").val[:65_537]
assign = {"feed_forward.": 4, "token.": 5, "position.": 5, "attention.": 5, "head.": 5}
mixed = model
for part, bits in assign.items():
    mixed = quantised_copy(mixed, bits, axis=0, layers=[part])
size = 0
for name, p in model.named_parameters():
    bits = next((b for part, b in assign.items() if part in name), None) if p.dim() >= 2 else None
    size += (p.numel() * bits + 7) // 8 + 4 * p.shape[0] if bits else 4 * p.numel()
print(f"bytes {size:,}; loss {full_loss(mixed, val):.4f}, change {full_loss(mixed, val) - full_loss(model, val):+.4f}")
q = model.blocks[3].feed_forward[2].weight.detach().abs()
print(f"weights above the 99.9th percentile: {int((q > q.quantile(0.999)).sum())}")
