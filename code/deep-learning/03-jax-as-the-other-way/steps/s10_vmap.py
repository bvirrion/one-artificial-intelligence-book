import time

import jax
import jax.numpy as jnp
import numpy as np


def loss_one(params, x, y):
    return (params["w"] @ x + params["b"] - y) ** 2


rng = np.random.default_rng(0)
x = jnp.array(rng.normal(size=(512, 64)), dtype=jnp.float32)
y = jnp.array(rng.normal(size=512), dtype=jnp.float32)
params = {"w": jnp.ones(64) * 0.1, "b": jnp.array(0.5)}

per_example_loss = jax.vmap(loss_one, in_axes=(None, 0, 0))
per_example_grad = jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0))
print("losses", per_example_loss(params, x, y).shape)
grads = jax.tree.map(jax.block_until_ready, per_example_grad(params, x, y))
print("grads", jax.tree.map(jnp.shape, grads))
batch = jax.grad(lambda p: jnp.mean(per_example_loss(p, x, y)))(params)
print("mean of per-example = batch gradient:", bool(jnp.allclose(grads["w"].mean(axis=0), batch["w"], atol=1e-5)))

fast = jax.jit(per_example_grad)
one = jax.jit(jax.grad(loss_one))
fast(params, x, y)["w"].block_until_ready()
one(params, x[0], y[0])["w"].block_until_ready()

start = time.perf_counter()
for _ in range(20):
    fast(params, x, y)["w"].block_until_ready()
vectorised = (time.perf_counter() - start) / 20
start = time.perf_counter()
for i in range(512):
    one(params, x[i], y[i])["w"].block_until_ready()
loop = time.perf_counter() - start
print(f"jit + vmap {vectorised * 1e3:.2f} ms, python loop over jit {loop * 1e3:.1f} ms")
