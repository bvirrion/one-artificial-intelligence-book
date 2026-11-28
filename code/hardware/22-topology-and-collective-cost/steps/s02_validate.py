"""lab.collectives on 4 loopback processes. A ping-pong between ranks 0 and 1 fits alpha and
beta; then ring and recursive-doubling all-reduces of 4 kB to 16 MB are timed, many in a row
between two barriers, and set beside s01's model with those constants. Then the constants
are fitted to the ring's own times instead, and used to predict doubling. Measured on the
laptop."""
import time

import numpy as np
import torch
from lab.collectives import all_reduce, barrier, recv, send
from loopback import run
from s01_recall import doubling, ring

SIZES = [4096, 65536, 2**20, 16 * 2**20]           # bytes of float32


def per_call(group, fn, n):
    inner = 20 if n <= 2**16 else 3
    times = []
    for _ in range(7):
        barrier(group)
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        barrier(group)                              # the slowest rank's finish
        times.append((time.perf_counter() - t0) / inner)
    return float(np.median(times[1:]))


def work(group):
    pingpong, measured = {}, {}
    for n in SIZES:
        x = torch.ones(n // 4)

        def trip(x=x):
            if group.rank == 0:
                send(group, 1, x)
                recv(group, 1, x)
            elif group.rank == 1:
                send(group, 0, recv(group, 0, x))
        pingpong[n] = per_call(group, trip, n) / 2
        for algo in ("ring", "doubling"):
            measured[algo, n] = per_call(
                group, lambda a=algo, x=x: all_reduce(group, x, "sum", a), n)
    return pingpong, measured


def fit(sizes, times):
    """alpha, beta of a + b n, weighted by 1/t."""
    b, a = np.polyfit(np.array(sizes, float), np.array(times), 1, w=1 / np.array(times))
    return a, b


if __name__ == "__main__":
    pingpong, measured = run(4, work)
    alpha, beta = fit(SIZES, [pingpong[n] for n in SIZES])
    a, b = fit(SIZES, [measured["ring", n] for n in SIZES])
    alpha_r, beta_r = a / 6, b / 1.5                # ring at P = 4: 6 alpha + 1.5 n beta
    for label, (al, be) in (("ping-pong", (alpha, beta)),
                            ("the ring's own times", (alpha_r, beta_r))):
        print(f"constants from {label}: alpha {1e6 * al:.1f} us, "
              f"1/beta {1 / be / 1e9:.2f} GB/s")
        print(f"{'bytes':>10s} {'ring ms':>8s} {'model':>7s} "
              f"{'doubling ms':>12s} {'model':>7s}")
        for n in SIZES:
            print(f"{n:10,d} {1e3 * measured['ring', n]:8.2f} {1e3 * ring(4, n, al, be):7.2f} "
                  f"{1e3 * measured['doubling', n]:12.2f} {1e3 * doubling(4, n, al, be):7.2f}")
