"""The very first a @ b in a process against the calls after it, n = 256 to 2,048, each size in
a fresh process: each call allocates its output, and the first allocation of a large block
comes from the operating system as fresh pages, faulted in on first touch (minor page faults,
counted with getrusage). Measured on this laptop, one thread."""
import subprocess
import sys

CHILD = """
import resource, sys, time
import numpy as np
from lab.timing import measure
n = int(sys.argv[1])
g = np.random.default_rng(0)
a, b = g.standard_normal((n, n), dtype=np.float32), g.standard_normal((n, n), dtype=np.float32)
f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
t0 = time.perf_counter()
a @ b
first = time.perf_counter() - t0
faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0
later = measure(lambda: a @ b, repeat=10, warmup=1).median
print(f"n {n:4d}: first call {first * 1e3:7.2f} ms, later median {later * 1e3:7.2f} ms,"
      f" ratio {first / later:4.2f}; first call {faults:5d} page faults")
"""
for n in (256, 512, 1024, 2048):
    print(subprocess.run([sys.executable, "-c", CHILD, str(n)], capture_output=True, text=True,
                         check=True).stdout, end="")
