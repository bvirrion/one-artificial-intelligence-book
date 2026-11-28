"""int4 weights with one scale per row against one scale per block of 32 weights (the block size
of the OCP microscaling formats), on rows with a few outliers, as trained weights have: 8,192
weights of a normal distribution with 8 of them at 10 standard deviations. Block scales are
kept in 16 bits, or in 8 bits as a power of two, as the microscaling formats do. The error of
the dequantised rows, and the bits each format spends per weight. Exact, in numpy."""
import numpy as np

g = np.random.default_rng(0)
w = g.standard_normal((64, 8192)).astype(np.float32)
w[np.arange(64)[:, None], g.integers(0, 8192, (64, 8))] = 10.0       # outliers


def int4(v, block, power_of_two=False):
    b = v.reshape(v.shape[0], -1, block)
    scale = np.abs(b).max(axis=2, keepdims=True) / 7
    if power_of_two:                                    # the next power of two up
        scale = 2.0 ** np.ceil(np.log2(scale))
    q = np.clip(np.round(b / scale), -8, 7)
    return (q * scale).reshape(v.shape), np.mean(q == 0)


for name, block, scale_bits, p2 in (("per row", 8192, 32, False),
                                    ("per block of 32, 16-bit scale", 32, 16, False),
                                    ("per block of 32, 8-bit power of 2", 32, 8, True)):
    deq, zero = int4(w, block, p2)
    rel = np.sqrt(np.mean((deq - w) ** 2) / np.mean(w**2))
    print(f"{name:34s}: {4 + scale_bits / block:5.2f} bits a weight, relative RMS error"
          f" {rel:.3f}, {zero:5.1%} rounded to 0")
