"""A Python int as a traced argument, as a static one, and what each one costs."""
import functools

import jax
import jax.numpy as jnp

traces = 0


@jax.jit
def repeat_traced(x, n):
    return x * n


@functools.partial(jax.jit, static_argnums=1)
def repeat_static(x, n):
    global traces
    traces += 1
    return jnp.concatenate([x] * n)


print("traced n as a number:", repeat_traced(jnp.ones(2), 3))
for n in (2, 3, 2, 4):
    print("static n", n, " result shape", repeat_static(jnp.ones(2), n).shape, " traces", traces)


@jax.jit
def repeat_wrong(x, n):
    return jnp.concatenate([x] * n)


try:
    repeat_wrong(jnp.ones(2), 3)
except TypeError as e:
    print(type(e).__name__, str(e).splitlines()[0][:70])
