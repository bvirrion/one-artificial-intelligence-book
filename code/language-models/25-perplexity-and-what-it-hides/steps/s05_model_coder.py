import lzma
import sys
import time
from pathlib import Path

from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from textcoder import CHAPTER, bound_bits, chapter, encode  # noqa: E402

text, ids = chapter()
xz = len(lzma.compress(text.encode("utf8"), preset=9 | lzma.PRESET_EXTREME))
print(f"{CHAPTER}: {len(text):,} characters, {len(ids):,} tokens; xz -9e {xz:,} bytes")
for tier in ("small", "base"):
    model, _ = base_model(tier)
    start = time.perf_counter()
    data = encode(model, ids)
    seconds = time.perf_counter() - start
    bound = bound_bits(model, ids) / 8
    weights = 2 * sum(p.numel() for p in model.parameters())
    per_char = 8 * len(data) / len(text)
    print(f"{tier}: {len(data):,} bytes, {per_char:.3f} bits per character,"
          f" {len(data) / xz:.2f} of xz; laptop {seconds:.1f} s")
    print(f"      bound {bound:,.0f} bytes, plus 4 for the length; "
          f"the weights at 16 bits: {weights:,} bytes")
