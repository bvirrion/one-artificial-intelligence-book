"""The sampler the textbooks describe: signal.setitimer sends a signal every millisecond, and
the handler records the frame it interrupts. Python runs the handler only between bytecodes,
so the ticks that fall inside a long C call arrive as one. Raw counts, and counts weighted by
the time since the previous sample."""
import collections
import signal
import time

import common  # noqa: F401
from s01_program import step

counts, weights, last = collections.Counter(), collections.Counter(), [0.0]


def handler(signum, frame):
    now = time.perf_counter()
    counts[frame.f_code.co_name] += 1
    weights[frame.f_code.co_name] += now - last[0]
    last[0] = now


signal.signal(signal.SIGALRM, handler)
last[0] = time.perf_counter()
signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
for _ in range(50):
    step()
signal.setitimer(signal.ITIMER_REAL, 0, 0)
n, w = sum(counts.values()), sum(weights.values())
print(f"{n} signals handled in 50 steps")
for name in sorted(counts):
    print(f"{name:12s} raw {counts[name] / n:6.1%}  time-weighted {weights[name] / w:6.1%}")
