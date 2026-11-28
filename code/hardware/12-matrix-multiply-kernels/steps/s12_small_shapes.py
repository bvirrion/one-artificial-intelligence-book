"""Small products: a @ b for n = 4 to 128 on one thread, as time per call and GFLOP/s; then
4,096 products of 16 x 16 matrices, one call each, against one batched call. Below a size,
the call costs more than the arithmetic. Measured on this laptop, medians of lab.timing."""
import numpy as np
from lab.timing import measure

g = np.random.default_rng(0)
for n in (4, 16, 32, 64, 128):
    a, b = (g.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    t = measure(lambda a=a, b=b: a @ b, repeat=200, warmup=20).median
    print(f"n {n:3d}: {t * 1e6:8.2f} us a call, {2 * n**3 / t / 1e9:6.2f} GFLOP/s")
a, b = (g.standard_normal((4096, 16, 16), dtype=np.float32) for _ in range(2))
loop = measure(lambda: [x @ y for x, y in zip(a, b, strict=True)], repeat=10, warmup=2).median
batched = measure(lambda: a @ b, repeat=10, warmup=2).median
flops = 4096 * 2 * 16**3
print(f"4,096 products of 16 x 16, one call each: {loop * 1e3:6.2f} ms,"
      f" {flops / loop / 1e9:5.2f} GFLOP/s")
print(f"4,096 products of 16 x 16, one batched call: {batched * 1e3:6.2f} ms,"
      f" {flops / batched / 1e9:5.2f} GFLOP/s")
