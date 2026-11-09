import jax.numpy as jnp

x = jnp.array([0.0, 1.0, 2.0])
y = x.at[0].set(9.0)
print("x", x, " y", y)
print("add", x.at[1].add(5.0))
x[0] = 9.0
