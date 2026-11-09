"""Predict how many times `f` is traced in each sequence of calls."""
import jax
import jax.numpy as jnp

traces = 0


@jax.jit
def f(x):
    global traces
    traces += 1
    return x * 2


calls = [
    ("float32 (3,)", jnp.zeros(3)),
    ("float32 (3,), other values", jnp.ones(3)),
    ("float32 (4,)", jnp.zeros(4)),
    ("int32 (3,)", jnp.zeros(3, dtype=jnp.int32)),
    ("python float", 1.0),
    ("another python float", 2.0),
    ("python int", 1),
    ("jnp.array(1.0)", jnp.array(1.0)),
    ("jnp.array(1.0, dtype=float32)", jnp.array(1.0, dtype=jnp.float32)),
]
for name, value in calls:
    f(value)
    print(f"{name:30s} traces {traces}")
