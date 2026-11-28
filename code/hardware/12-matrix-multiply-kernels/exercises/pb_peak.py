"""How close to the peak: s11's ladder run three times, the median of each rung at n = 512 and
1,024, its share of the measured single-core peak (151.1 GFLOP/s), the factor each step of the
ladder bought over the one before it, and the gap from this chapter's best kernel to the BLAS
in use. Measured on this laptop, one thread; about 80 seconds."""
import re
import statistics
import subprocess
import sys

from common import STEPS

PEAK = 151.1
runs = [subprocess.run([sys.executable, str(STEPS / "s11_ladder.py")], capture_output=True,
                       text=True, check=True).stdout for _ in range(3)]
rates = {}
for out in runs:
    for line in out.splitlines():
        m = re.match(r"n +(\d+) +(.+?) +([\d.]+) GFLOP/s", line)
        rates.setdefault((int(m[1]), m[2]), []).append(float(m[3]))
for n in (512, 1024):
    rungs = [(name, statistics.median(v)) for (size, name), v in rates.items() if size == n]
    previous = None
    for name, rate in rungs:
        step = f", x{rate / previous:5.2f} over the rung before" if previous else ""
        print(f"n {n:4d}  {name:24s} {rate:6.1f} GFLOP/s, {rate / PEAK:6.1%} of peak{step}")
        previous = rate
    ours, blas = dict(rungs)["packed micro-kernel"], max(dict(rungs)["numpy (OpenBLAS)"],
                                                          dict(rungs)["torch (MKL)"])
    factors = [(b / a, name) for (_, a), (name, b) in zip(rungs, rungs[1:], strict=False)]
    big, where = max(factors)
    print(f"n {n:4d}: best kernel {ours / PEAK:.1%} of peak, BLAS {blas / PEAK:.1%},"
          f" BLAS / ours {blas / ours:.2f}; largest step: {where} (x{big:.2f})")
