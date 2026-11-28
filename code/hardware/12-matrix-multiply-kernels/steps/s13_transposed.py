"""a @ b with b in four layouts at n = 1,024: contiguous, a transposed view (b.T), a transposed
copy, and every other column of a 1,024 x 2,048 matrix (a strided view). The BLAS takes a
transposed operand as a flag; the strided view has no unit stride in either direction, which a
BLAS call cannot describe. Measured on this laptop, medians of lab.timing, one thread."""
import numpy as np
from lab.timing import measure

g = np.random.default_rng(0)
a, b = (g.standard_normal((1024, 1024), dtype=np.float32) for _ in range(2))
wide = g.standard_normal((1024, 2048), dtype=np.float32)
cases = {"b contiguous": b, "b.T, a view": b.T, "b.T copied": np.ascontiguousarray(b.T),
         "wide[:, ::2], strided": wide[:, ::2]}
for name, operand in cases.items():
    t = measure(lambda operand=operand: a @ operand, repeat=15, warmup=3).median
    print(f"{name:22s}: {t * 1e3:6.2f} ms, C-contiguous {operand.flags.c_contiguous!s:5s},"
          f" strides {operand.strides}")
