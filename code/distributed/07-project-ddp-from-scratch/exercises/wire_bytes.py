"""Exercise 1: the bytes one training step puts on the wire, counted from the model."""
from lab.data import load_sample
from lab.model import TinyGPT

tok, _ = load_sample()
n = sum(p.numel() for p in TinyGPT(tok.vocab_size, d=32, block_size=32).parameters())
frame = 8 + 4 * n  # the length header, then n float32 values
print(f"TinyGPT, width 32: {n:,} parameters; one gradient frame is {frame:,} bytes")
for world in (2, 4, 8):
    print(f"{world} ranks: rank 0 receives {(world - 1) * frame:,} bytes and sends {(world - 1) * frame:,}; "
          f"every other rank sends {frame:,} and receives {frame:,}")
