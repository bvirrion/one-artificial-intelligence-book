"""The jaxpr of the gradient of s01's function: the primitives JAX adds to differentiate it,
and the compiled gradient's fusions and bytes against the forward's."""
import collections

import common  # noqa: F401
import jax
from xla import X, cost, gelu_sum, hlo

for name, f in (("forward", gelu_sum), ("gradient", jax.grad(gelu_sum))):
    eqns = jax.make_jaxpr(f)(X).eqns
    kinds = collections.Counter(str(e.primitive) for e in eqns)
    compiled = jax.jit(f).lower(X).compile()
    print(f"{name:8s}: {len(eqns):2d} primitives, {hlo(compiled).count(' fusion(')} fusion,"
          f" {cost(compiled)['bytes'] / 2**20:.2f} MiB accessed")
    print("    " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items())))
