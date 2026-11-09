import jax
import jax.numpy as jnp

key = jax.random.key(0)
print("key", key)


def dropout_mask(key, shape, p=0.5):
    return jax.random.bernoulli(key, 1 - p, shape)


a = dropout_mask(key, (12,))
b = dropout_mask(key, (12,))
print("same key twice:", jnp.array_equal(a, b))
print(a.astype(int))
print(b.astype(int))

key, k1, k2 = jax.random.split(key, 3)
c, d = dropout_mask(k1, (12,)), dropout_mask(k2, (12,))
print("after split:", jnp.array_equal(c, d))
print(c.astype(int))
print(d.astype(int))
print("reproducible:", jnp.array_equal(c, dropout_mask(jax.random.split(jax.random.key(0), 3)[1], (12,))))
