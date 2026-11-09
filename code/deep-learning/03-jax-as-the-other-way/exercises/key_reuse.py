"""Two dropout layers with one key: how often is a unit dropped in both?"""
import jax
import jax.numpy as jnp

key = jax.random.key(0)
N, P = 1_000_000, 0.3


def dropped(k):
    return jax.random.bernoulli(k, P, (N,))


a, b = dropped(key), dropped(key)
print("same key    both dropped", round(float(jnp.mean(a & b)), 4), " expected if independent", round(P * P, 4))
k1, k2 = jax.random.split(key)
c, d = dropped(k1), dropped(k2)
print("split       both dropped", round(float(jnp.mean(c & d)), 4))
e, f = dropped(jax.random.fold_in(key, 0)), dropped(jax.random.fold_in(key, 1))
print("fold_in     both dropped", round(float(jnp.mean(e & f)), 4))
n1, n2 = jax.random.split(jax.random.key(1))
x = jax.random.normal(n1, (N,))
y = jax.random.normal(n1, (N,))
z = jax.random.uniform(n1, (N,))
print("normal, same key twice, correlation", round(float(jnp.corrcoef(x, y)[0, 1]), 4))
print("normal and uniform from one key, correlation", round(float(jnp.corrcoef(x, z)[0, 1]), 4))
print("two keys split apart, correlation", round(float(jnp.corrcoef(x, jax.random.normal(n2, (N,)))[0, 1]), 4))
