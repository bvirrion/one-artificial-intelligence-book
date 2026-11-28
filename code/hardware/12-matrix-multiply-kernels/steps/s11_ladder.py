"""The ladder: every version of this chapter at n = 512 and 1,024, as GFLOP/s and as a share of
the single-core peak chapter 5 measured, 151.1 GFLOP/s (AVX2 fused multiply-adds, ten
accumulators). The C++ steps are compiled here, the BLAS calls timed with lab.timing. Measured
on this laptop, one thread; the C++ steps report the best of three or five runs."""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from lab.timing import measure

PEAK = 151.1
STEPS = Path(__file__).resolve().parent


def build(src, flags, out):
    subprocess.run(["g++", "-std=c++20", *flags, "-o", out, STEPS / src], check=True)
    return out


def gflops(cmd, pattern):
    line = next(x for x in subprocess.run(cmd, capture_output=True, text=True, check=True)
                .stdout.splitlines() if re.search(pattern, x))
    return float(re.search(r"([\d.]+) GFLOP/s", line).group(1))


def blas(fn, n):
    return 2 * n**3 / measure(fn, repeat=15, warmup=3).median / 1e9


with tempfile.TemporaryDirectory() as tmp:
    naive = build("s01_naive.cpp", ["-O2"], f"{tmp}/naive")
    blocked = build("s04_blocked.cpp", ["-O2"], f"{tmp}/blocked")
    vector = build("s04_blocked.cpp", ["-O3", "-mavx2", "-mfma"], f"{tmp}/vector")
    micro = build("s07_microkernel.cpp", ["-O2"], f"{tmp}/micro")
    for n in (512, 1024):
        g = np.random.default_rng(0)
        a, b = (g.standard_normal((n, n), dtype=np.float32) for _ in range(2))
        ta, tb = torch.from_numpy(a), torch.from_numpy(b)
        rungs = [("naive ijk, -O2", gflops([naive, str(n)], "ijk")),
                 ("ikj order, -O2", gflops([blocked, str(n)], "tile   0")),
                 ("ikj, vectorised", gflops([vector, str(n)], "tile   0")),
                 ("blocked 256, vectorised", gflops([vector, str(n)], "tile 256")),
                 ("packed micro-kernel", gflops([micro, str(n)], "micro")),
                 ("numpy (OpenBLAS)", blas(lambda a=a, b=b: a @ b, n)),
                 ("torch (MKL)", blas(lambda x=ta, y=tb: x @ y, n))]
        for name, rate in rungs:
            print(f"n {n:4d}  {name:24s} {rate:6.1f} GFLOP/s  {rate / PEAK:6.1%} of peak")
