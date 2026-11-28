"""The array on 8-bit integer inputs with 32-bit integer partial sums, against numpy's exact
integer product and its float32 product, for dot products of 64 to 1,024 terms."""
import numpy as np
from systolic_array import SystolicArray

rng = np.random.default_rng(0)
for K in (64, 256, 1024):
    A = rng.integers(-128, 128, size=(16, K))          # int8 values
    W = rng.integers(-128, 128, size=(K, 16))
    exact = A @ W                                      # numpy, in 64-bit integers
    C = SystolicArray(64, acc_dtype=np.int32).matmul(A, W)
    f32 = A.astype(np.float32) @ W.astype(np.float32)
    print(f"K = {K:4d}: int32 array exact: {np.array_equal(C, exact)}; "
          f"float32 equal: {np.array_equal(f32, exact)}; largest |sum| {np.abs(exact).max():,}")
bound = 128 * 128
print(f"a product is at most {bound:,} in size: a sum of K needs {bound.bit_length()} bits, "
      f"plus log2(K), plus a sign")
