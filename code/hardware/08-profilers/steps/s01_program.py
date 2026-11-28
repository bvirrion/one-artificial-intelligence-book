"""The program the chapter profiles: a toy training loop whose step multiplies two 1024 x 1024
matrices (the hot part) and calls a small helper 50,000 times (the cold part). Timed by hand,
with the stopwatch around the whole step and around each part."""
import time

import torch

torch.set_num_threads(1)
g = torch.Generator().manual_seed(0)
X, W = torch.randn(1024, 1024, generator=g), torch.randn(1024, 1024, generator=g)
CALLS = 50_000


def product():
    return X @ W


def helper(i):
    return i % 7 == 0


def bookkeeping():
    return sum(helper(i) for i in range(CALLS))


def step():
    product()
    return bookkeeping()


def clocked(fn, repeat=20):
    fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sorted(times)[repeat // 2]


if __name__ == "__main__":
    whole, hot, cold = clocked(step), clocked(product), clocked(bookkeeping)
    print(f"step {whole * 1e3:.2f} ms: product {hot * 1e3:.2f} ms, "
          f"bookkeeping {cold * 1e3:.2f} ms")
    parts = hot + cold
    print(f"true shares: product {hot / parts:.0%}, bookkeeping {cold / parts:.0%}")
