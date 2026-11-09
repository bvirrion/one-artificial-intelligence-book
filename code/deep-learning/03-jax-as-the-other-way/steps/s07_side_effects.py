import jax
import jax.numpy as jnp

seen = []
count = 0


@jax.jit
def step(x):
    global count
    count += 1
    seen.append(x)
    return x + 1.0


for i in range(5):
    step(jnp.array(float(i)))
print("called 5 times; count", count, " list holds", seen)
