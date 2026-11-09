"""Clip each example's gradient, then average: one line with vmap, and not the same as clipping the mean."""
import jax
import jax.numpy as jnp
import numpy as np

rng = np.random.default_rng(0)
x = jnp.array(rng.normal(size=(256, 8)), dtype=jnp.float32)
y = jnp.array(rng.normal(size=256), dtype=jnp.float32)
y = y.at[0].set(100.0)
w = jnp.zeros(8)


def loss_one(w, x, y):
    return (w @ x - y) ** 2


grads = jax.vmap(jax.grad(loss_one), in_axes=(None, 0, 0))(w, x, y)
norms = jnp.linalg.norm(grads, axis=1)
print("shape", grads.shape, " largest norm", round(float(norms.max()), 1), end="")
print(" median", round(float(jnp.median(norms)), 2))
LIMIT = 1.0
per_example = grads * jnp.minimum(1.0, LIMIT / norms)[:, None]
mean_of_clipped = per_example.mean(axis=0)
mean = grads.mean(axis=0)
clipped_mean = mean * min(1.0, LIMIT / float(jnp.linalg.norm(mean)))
print("norm of the mean                ", round(float(jnp.linalg.norm(mean)), 3))
print("norm of the clipped mean        ", round(float(jnp.linalg.norm(clipped_mean)), 3))
print("norm of the mean of clipped     ", round(float(jnp.linalg.norm(mean_of_clipped)), 3))
first = grads[0] / norms[0]
share = float(jnp.linalg.norm(grads[0] / 256) / jnp.linalg.norm(mean))
print("share of the outlier in the mean", round(share, 3))
print("cosine to the outlier: mean", round(float(mean @ first / jnp.linalg.norm(mean)), 3),
      " mean of clipped", round(float(mean_of_clipped @ first / jnp.linalg.norm(mean_of_clipped)), 3))
