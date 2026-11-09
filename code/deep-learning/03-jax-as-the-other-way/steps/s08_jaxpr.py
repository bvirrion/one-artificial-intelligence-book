import jax
import jax.numpy as jnp


def f(x):
    return jnp.sum(x**2) + 1.0


print(jax.make_jaxpr(f)(jnp.zeros(3)))


@jax.jit
def clip_where(x):
    return jnp.where(x > 0, x, 0.0)


print("where", clip_where(jnp.array(-2.0)), clip_where(jnp.array(3.0)))


@jax.jit
def clip_if(x):
    if x > 0:
        return x
    return 0.0


clip_if(jnp.array(3.0))
