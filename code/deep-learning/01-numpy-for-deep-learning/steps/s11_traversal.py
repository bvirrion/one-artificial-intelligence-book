import time

import numpy as np

n = 4096
c = np.random.default_rng(0).random((n, n))
f = c.copy(order="F")
print("C strides", c.strides, " F strides", f.strides, f" {c.nbytes / 2**20:.0f} MiB each")


def report(label, fn):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    print(f"{label:26s}{min(times) / n**2 * 1e9:6.2f} ns per element")


def walks(a):
    return {"slice by rows": lambda: [a[i, :].sum() for i in range(n)],
            "slice by columns": lambda: [a[:, j].sum() for j in range(n)],
            "sum(axis=0)": lambda: a.sum(axis=0),
            "sum(axis=1)": lambda: a.sum(axis=1)}


for order, a in (("C", c), ("F", f)):
    for walk, fn in walks(a).items():
        report(f"{order} order, {walk}", fn)
