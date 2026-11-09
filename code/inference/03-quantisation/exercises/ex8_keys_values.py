"""Exercise 8: listing s14's cache with keys and values rounded to different bit counts."""
from pathlib import Path

source = (Path(__file__).resolve().parents[1] / "steps" / "s14_quant_kv.py").read_text(encoding="utf8")
source = source[: source.index("d, heads, layers")]  # model, val, stored, cached_loss; then keys get their own bits
source = source.replace("def cached_loss(bits):", "def cached_loss(bits, key_bits):")
source = source.replace("attention.key(x)), bits)", "attention.key(x)), key_bits)")
exec(source)
for key_bits, value_bits in [(32, 32), (3, 8), (8, 3), (2, 8), (8, 2)]:
    print(f"keys {key_bits:2d} bits, values {value_bits:2d} bits: {cached_loss(value_bits, key_bits):.4f}")  # noqa: F821
