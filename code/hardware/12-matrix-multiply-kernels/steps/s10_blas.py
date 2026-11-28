"""Which BLAS this environment uses, and what it does with a @ b on one thread: numpy (OpenBLAS)
and torch (MKL) at n = 512, 1,024 and 2,048, the median of 15 calls after 3 warm-ups.
Measured on this laptop."""
import numpy as np
import torch
from lab.timing import measure

blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
print(f"numpy: {blas['name']} {blas['version']};",
      "torch: MKL" if torch.backends.mkl.is_available() else "torch: no MKL",
      f"(threads: numpy via OPENBLAS_NUM_THREADS, torch {torch.get_num_threads()})")
for n in (512, 1024, 2048):
    g = np.random.default_rng(0)
    a, b = (g.standard_normal((n, n), dtype=np.float32) for _ in range(2))
    ta, tb = torch.from_numpy(a), torch.from_numpy(b)
    for name, fn in (("numpy", lambda a=a, b=b: a @ b), ("torch", lambda x=ta, y=tb: x @ y)):
        t = measure(fn, repeat=15, warmup=3).median
        print(f"{name}, n {n:4d}: {t * 1e3:7.2f} ms, {2 * n**3 / t / 1e9:6.1f} GFLOP/s")
