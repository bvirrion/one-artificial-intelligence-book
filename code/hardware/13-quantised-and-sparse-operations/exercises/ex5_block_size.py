"""s08's int4 rows (normal weights, 8 outliers in 8,192) with block scales from 8 to 8,192
weights a block, the scale stored in 16 bits or as an 8-bit power of two: bits a weight and
relative RMS error for each. Exact."""
import numpy as np

g = np.random.default_rng(0)
w = g.standard_normal((64, 8192)).astype(np.float32)
w[np.arange(64)[:, None], g.integers(0, 8192, (64, 8))] = 10.0


def rel_error(block, power_of_two):
    b = w.reshape(64, -1, block)
    scale = np.abs(b).max(axis=2, keepdims=True) / 7
    if power_of_two:
        scale = 2.0 ** np.ceil(np.log2(scale))
    deq = np.clip(np.round(b / scale), -8, 7) * scale
    return np.sqrt(np.mean((deq - b) ** 2) / np.mean(b**2))


for block in (8, 16, 32, 64, 128, 1024, 8192):
    print(f"block {block:5d}: 16-bit scale {4 + 16 / block:5.2f} bits, error"
          f" {rel_error(block, False):.3f}; power of 2 {4 + 8 / block:5.2f} bits, error"
          f" {rel_error(block, True):.3f}")
