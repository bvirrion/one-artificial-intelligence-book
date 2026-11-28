"""A jitted function called on 20 lengths, and with a Python float that
changes, passed as a traced argument and as a static one: compilations counted. Then
calls whose float never repeats, timed against eager on this laptop, one core."""
import collections
import itertools

import jax
import jax.numpy as jnp
from lab.timing import interleave, ratio_interval

COMPILES = collections.Counter()
jax.monitoring.register_event_duration_secs_listener(      # JAX reports each compile
    lambda event, secs, **kw: COMPILES.update(["backend_compile" in event]))


def f(x, scale):
    return jnp.tanh(x * scale).sum()


def compiles(calls):
    """XLA compilations made while running calls, from an empty cache."""
    jax.clear_caches()
    COMPILES.clear()
    for call in calls:
        call().block_until_ready()
    return COMPILES[True]


traced, static = jax.jit(f), jax.jit(f, static_argnums=1)
xs = [jnp.ones(n) for n in range(100, 2_100, 100)]                # 20 lengths
x = jnp.ones(1_000)
cases = {"20 lengths, jit": [lambda x=x: traced(x, 0.5) for x in xs],
         "20 floats, traced": [lambda s=s: traced(x, s / 10) for s in range(20)],
         "20 floats, static": [lambda s=s: static(x, s / 10) for s in range(20)],
         "20 floats, eager": [lambda s=s: f(x, s / 10) for s in range(20)]}
for name, calls in cases.items():
    print(f"{name:18s}: {compiles(calls):2d} compilations")
fresh = itertools.count()                     # floats that never repeat
calls = {"eager": f, "traced": traced, "static": static}
runs = interleave({k: lambda g=g: g(x, next(fresh) / 1e6).block_until_ready()
                   for k, g in calls.items()}, rounds=5, repeat=4, warmup=2)
for name, t in runs.items():
    print(f"a call, {name:6s}: {t.median * 1e3:7.3f} ms")
r, lo, hi = ratio_interval(runs["eager"], runs["static"])
print(f"static / eager: {r:.0f} [{lo:.0f}, {hi:.0f}]")
