import time

import numpy as np

a = np.random.default_rng(0).random(1_000_000)
as_list = a.tolist()
print("a[0] is a", type(a[0]).__name__, "of", a[0].__sizeof__(), "bytes")


def index_only():
    for i in range(len(a)):
        a[i]


def index_and_add(xs=a):
    total = 0.0
    for i in range(len(xs)):
        total += xs[i]


for name, f in (("array, index only", index_only), ("array, index and add", index_and_add),
                ("list, index and add", lambda: index_and_add(as_list)), ("a.sum()", a.sum)):
    times = []
    for _ in range(3):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    print(f"{name:22s}{min(times) / len(a) * 1e9:6.1f} ns per element")
