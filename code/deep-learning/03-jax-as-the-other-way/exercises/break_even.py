"""When does a jit pay? The compile against the time saved per call, for two sizes of function."""
import functools
import statistics
import time

import jax
import jax.numpy as jnp


def layers(x, depth):
    for _ in range(depth):
        x = jnp.tanh(x) * 1.01 + 0.1
    return x.sum()


def timed(fn, x, reps):
    out = []
    for _ in range(reps):
        start = time.perf_counter()
        fn(x).block_until_ready()
        out.append(time.perf_counter() - start)
    return statistics.median(out)


for depth, size in ((5, 16), (50, 16), (50, 16384)):
    x = jnp.ones(size)
    plain = functools.partial(layers, depth=depth)
    jitted = jax.jit(plain)
    start = time.perf_counter()
    jitted(x).block_until_ready()
    first = time.perf_counter() - start
    fast = timed(jitted, x, 200)
    slow = timed(plain, x, 30)
    print(f"depth {depth:2d} size {size:5d}: slow/fast {slow / fast:6.1f}, first/fast {first / fast:8.0f}, "
          f"break-even after {first / max(slow - fast, 1e-9):6.0f} calls")
