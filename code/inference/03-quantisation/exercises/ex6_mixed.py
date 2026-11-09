"""Exercise 6: every matrix at 4 bits per row except one part kept at 8; and the sum of s08's changes as a forecast."""
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import matrices, quantised_copy

model, tok = base_model()
val = load_corpus("base").val[:65_537]
base = full_loss(model, val)
parts = ["token.", "position.", "attention.", "feed_forward.", "head."]
print(f"all at 4 bits per row: {full_loss(quantised_copy(model, 4, axis=0), val) - base:+.4f}")
for keep in parts:
    rest = [p for p in parts if p != keep]
    mixed = quantised_copy(quantised_copy(model, 4, axis=0, layers=rest), 8, axis=0, layers=[keep])
    kept = sum(p.numel() for _, p in matrices(model, [keep]))
    print(f"{keep:14s} kept at 8 bits ({kept:,} weights): {full_loss(mixed, val) - base:+.4f}")
