"""How compile time grows with the program: chains of 8 to 512 elementwise operations
(s05's eight, repeated), traced, lowered and compiled from an empty cache; then a call of
the compiled chain and of the chain op by op, and the calls after which compiling pays.
Timed on this laptop, one core; the median of five compilations each."""
import statistics
import time

import common  # noqa: F401
import jax
import jax.numpy as jnp
from lab.timing import measure

OPS = [lambda x: x * 1.01, lambda x: x + 0.5, jnp.sin, lambda x: x * x,      # s05's eight
       jnp.tanh, lambda x: x - 0.25, jnp.exp, lambda x: x * 0.5]


def op_by_op(x, n):
    for i in range(n):
        x = one_by_one[i % len(OPS)](x)
    return x


def chain_of(n):
    def f(x):
        for i in range(n):
            x = OPS[i % len(OPS)](x)
        return x
    return f


x = jnp.linspace(-1.0, 1.0, 1_000)
one_by_one = [jax.jit(op) for op in OPS]
for n in (8, 32, 128, 512):
    times = []
    for _ in range(5):
        jax.clear_caches()
        start = time.perf_counter()
        compiled = jax.jit(chain_of(n)).lower(x).compile()
        times.append(time.perf_counter() - start)
    jit_call = measure(lambda c=compiled: c(x).block_until_ready(), repeat=50).median
    eager = measure(lambda n=n: op_by_op(x, n).block_until_ready(), repeat=10).median
    pays = statistics.median(times) / (eager - jit_call)
    print(f"{n:3d} operations: compile {statistics.median(times) * 1e3:6.1f} ms; a call"
          f" {jit_call * 1e6:5.1f} us, op by op {eager * 1e6:6.0f} us; pays after {pays:4.0f} calls")
