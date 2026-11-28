"""The chapter's function, GELU then a sum, traced by JAX into a jaxpr: one line per
primitive, every shape and dtype known, no Python left."""
import jax
from xla import X, gelu_sum

print(jax.make_jaxpr(gelu_sum)(X))
