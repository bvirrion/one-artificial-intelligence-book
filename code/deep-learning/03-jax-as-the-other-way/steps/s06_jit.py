import time

import jax
import jax.numpy as jnp


def loss(params, x, y):
    pred = params["w"] * x + params["b"]
    return jnp.mean((pred - y) ** 2)


x = jnp.array([0.0, 1.0, 2.0, 3.0])
y = jnp.array([1.0, 3.0, 5.0, 7.0])
params = {"w": jnp.array(0.0), "b": jnp.array(0.0)}
print("loss", loss(params, x, y))
print("type", type(x).__name__, " dtype", x.dtype, " shape", x.shape)

grads = jax.grad(loss)(params, x, y)
print("grads", grads)
value, grads = jax.value_and_grad(loss)(params, x, y)
print("value", value, " same shape as params:", jax.tree.map(jnp.shape, grads))


@jax.jit
def sgd_step(params, x, y, lr):
    print("  tracing sgd_step, with x =", x)
    value, grads = jax.value_and_grad(loss)(params, x, y)
    new = jax.tree.map(lambda p, g: p - lr * g, params, grads)
    return new, value


times = []
for step in range(201):
    start = time.perf_counter()
    params, value = sgd_step(params, x, y, 0.05)
    value.block_until_ready()
    times.append(time.perf_counter() - start)
    if step % 100 == 0:
        print(f"step {step:3d}  loss {value:.4f}")
print(f"first call {times[0] * 1e3:.1f} ms, later calls {sorted(times[1:])[100] * 1e6:.0f} us")
print("w", params["w"], " b", params["b"])
