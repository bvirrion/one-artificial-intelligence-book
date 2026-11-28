"""s08's 20 lengths, padded up to a power of two before the jitted call, with a mask so the
padding does not count: how many programs are compiled, and the result against the
unpadded one."""
import common  # noqa: F401
import jax
import jax.numpy as jnp


@jax.jit
def masked_f(x, valid):
    return jnp.where(valid, jnp.tanh(x * 0.5), 0.0).sum()


def bucket(n):
    return 1 << (n - 1).bit_length()                        # next power of two


worst = 0.0
for n in range(100, 2_100, 100):
    x = jnp.linspace(0.0, 1.0, n)
    size = bucket(n)
    padded = jnp.pad(x, (0, size - n))
    got = masked_f(padded, jnp.arange(size) < n)
    worst = max(worst, abs(float(got) - float(jnp.tanh(x * 0.5).sum())))
sizes = sorted({bucket(n) for n in range(100, 2_100, 100)})
print(f"20 lengths, {masked_f._cache_size()} programs, for sizes {sizes}")
print(f"largest difference from the unpadded sum: {worst:.1e}")
