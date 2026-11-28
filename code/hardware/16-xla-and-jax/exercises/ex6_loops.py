"""A Python loop of 100 steps inside a jitted function, against lax.fori_loop: jaxpr length,
the HLO's while loops, and the results."""
import common  # noqa: F401
import jax
import jax.numpy as jnp
from jax import lax
from xla import hlo


def unrolled(x):
    for _ in range(100):
        x = jnp.sin(x) * 0.9 + 0.1
    return x


def rolled(x):
    return lax.fori_loop(0, 100, lambda i, x: jnp.sin(x) * 0.9 + 0.1, x)


x = jnp.linspace(0.0, 1.0, 1_000)
for f in (unrolled, rolled):
    jaxpr = jax.make_jaxpr(f)(x)
    text = hlo(jax.jit(f).lower(x).compile())
    print(f"{f.__name__:8s}: {len(jaxpr.eqns):3d} jaxpr equations, {text.count(' while(')} while"
          f" loop, {text.count(' sine(')} sine in the compiled HLO")
print(f"same values: {bool(jnp.allclose(unrolled(x), rolled(x)))}")
