import jax
import jax.numpy as jnp

traces = 0


@jax.jit
def total(x):
    global traces
    traces += 1
    return jnp.sum(x)


for shape in ((8,), (8,), (16,), (8,), (16,)):
    total(jnp.zeros(shape))
    print("shape", shape, " traces so far", traces)
total(jnp.zeros((8,), dtype=jnp.int32))
print("int32 of shape (8,):  traces so far", traces)

lr = 0.1


@jax.jit
def step(w):
    return w - lr * 1.0


print("lr = 0.1:", step(jnp.array(1.0)))
lr = 0.0
print("lr = 0.0:", step(jnp.array(1.0)), " (recompiled by a new shape:", step(jnp.ones(2)), ")")
