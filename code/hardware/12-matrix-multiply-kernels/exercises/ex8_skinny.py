"""Products with few rows, as in decoding one token at a time: (m x 4,096) @ (4,096 x 4,096) for
m = 1 to 1,024 with numpy's BLAS, one thread. Each FLOP count is 2 m 4,096^2; the bytes are at
least the weight matrix, 64 MiB, read once. Against a roof with chapter 5's measured peak,
151.1 GFLOP/s, and its measured triad bandwidth, 24.0 GB/s. Measured on this laptop."""
import numpy as np
from lab.roofline import Roof, intensity
from lab.timing import measure

roof = Roof(151.1e9, 24.0e9, "laptop core")
k = n = 4096
g = np.random.default_rng(0)
w = g.standard_normal((k, n), dtype=np.float32)
print(roof)
for m in (1, 4, 16, 64, 256, 1024):
    x = g.standard_normal((m, k), dtype=np.float32)
    t = measure(lambda x=x: x @ w, repeat=7, warmup=2).median
    flops, nbytes = 2 * m * k * n, 4 * (m * k + k * n + m * n)
    i = intensity(flops, nbytes)
    print(f"m {m:4d}: {t * 1e3:7.2f} ms, {flops / t / 1e9:6.1f} GFLOP/s, intensity {i:6.1f}"
          f" FLOP/byte, roof {roof.attainable(i) / 1e9:6.1f} GFLOP/s")
