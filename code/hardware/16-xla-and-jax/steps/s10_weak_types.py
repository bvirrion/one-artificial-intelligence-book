"""A bfloat16 array scaled by a Python float, then by a float32 scalar holding the same value.
The Python float is weakly typed and takes the array's type; the float32 scalar is not, so
the result is promoted, and JAX compiles a program for each new kind of input."""
import jax
import jax.numpy as jnp

scale = jax.jit(lambda x, s: x * s)
x = jnp.ones(1_000, jnp.bfloat16)
for s in (2.0, 3.0, 2, jnp.asarray(2.0), jnp.float32(2.0), jnp.float32(3.0)):
    y = scale(x, s)
    kind = "Python " + type(s).__name__ if not isinstance(s, jax.Array) else "jax.Array"
    print(f"{kind:13s} {str(jax.typeof(jnp.asarray(s))):11s} -> {str(y.dtype):8s}, "
          f"{y.nbytes:4d} bytes; programs so far {scale._cache_size()}")
