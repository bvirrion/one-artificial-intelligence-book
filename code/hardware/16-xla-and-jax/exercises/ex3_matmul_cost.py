"""XLA's cost analysis of a square float32 matrix product at three sizes against the
counts of chapter 5: 2 n^3 flops, and 3 n^2 floats read or written once each."""
import common  # noqa: F401
import jax
import jax.numpy as jnp
from xla import cost

for n in (128, 512, 2048):
    a = jnp.ones((n, n))
    c = cost(jax.jit(jnp.matmul).lower(a, a).compile())
    print(f"n {n:4d}: flops {c['flops']:.4g} (2n^3 {2 * n**3:.4g}), bytes {c['bytes']:.4g}"
          f" (12n^2 {12 * n**2:.4g}), intensity {c['flops'] / c['bytes']:6.1f} flop/B")
