"""XLA's cost analysis of the compiled function against the sum of its primitives each
compiled alone, as an eager framework would run them: flops and bytes accessed."""
import jax
import jax.extend
import jax.numpy as jnp
from xla import X, cost, gelu_sum

fused = cost(jax.jit(gelu_sum).lower(X).compile())
alone = {"flops": 0.0, "bytes": 0.0}
for eqn in jax.make_jaxpr(gelu_sum)(X).eqns:          # one primitive, compiled by itself
    args = [v.val if isinstance(v, jax.extend.core.Literal) else jnp.ones(v.aval.shape)
            for v in eqn.invars]
    c = cost(jax.jit(lambda *a, e=eqn: e.primitive.bind(*a, **e.params)).lower(*args).compile())
    print(f"  {str(eqn.primitive):12s} {c['bytes'] / 2**20:6.2f} MiB")
    alone = {k: alone[k] + c[k] for k in alone}
print(f"primitives alone: {alone['flops'] / 1e6:5.2f} Mflop, {alone['bytes'] / 2**20:6.2f} MiB")
print(f"compiled whole  : {fused['flops'] / 1e6:5.2f} Mflop, {fused['bytes'] / 2**20:6.2f} MiB,"
      f" {alone['bytes'] / fused['bytes']:.1f} times fewer bytes")
