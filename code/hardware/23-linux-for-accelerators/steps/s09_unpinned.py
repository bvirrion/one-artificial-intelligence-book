"""One benchmark, a product of two 384 x 384 matrices repeated, run 40 times free to move and
then 40 times pinned to CPU 4; then both again while another process spins on CPU 4. The median
and the spread of each. Measured on the laptop."""
import os
import subprocess
import sys

import numpy as np
from lab.timing import measure

ALL = os.sched_getaffinity(0)
a = np.random.default_rng(0).standard_normal((384, 384), dtype=np.float32)


def work():
    for _ in range(20):
        a @ a


def report(label):
    free = measure(work, repeat=40, warmup=3)                 # never pinned
    os.sched_setaffinity(0, {4})
    pinned = measure(work, repeat=40, warmup=3)
    os.sched_setaffinity(0, ALL)
    for name, t in (("free", free), ("pinned", pinned)):
        print(f"{label}, {name:6s} {t.ms(2)}, slowest {1e3 * max(t.times):6.2f} ms; "
              f"90% over 10%: {t.q90 / t.q10:.3f}")


report("quiet")
spin = "import os; os.sched_setaffinity(0, {4})\nwhile True: pass"
neighbour = subprocess.Popen([sys.executable, "-c", spin])
try:
    report("CPU 4 busy")
finally:
    neighbour.kill()
    neighbour.wait()
