"""The weekend problem: a layer norm over the rows of a 1024 x 1024 float32 matrix. What XLA's
CPU backend fused, the order its entry runs things in, the bytes its cost analysis counts,
and the least a single pass could move."""
import re

import common  # noqa: F401
import jax
import jax.numpy as jnp
from xla import cost, hlo


def layer_norm(x, g, b):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + 1e-5) * g + b


x = jax.random.normal(jax.random.key(0), (1024, 1024))
g, b = jnp.ones(1024), jnp.zeros(1024)
print(f"jaxpr: {len(jax.make_jaxpr(layer_norm)(x, g, b).eqns)} primitives")
compiled = jax.jit(layer_norm).lower(x, g, b).compile()
text = hlo(compiled)
entry = text[text.index("ENTRY"):].split("\n}")[0]
ops = re.findall(r"= \S+ ([\w-]+)\(", entry)
print("entry runs:", ", ".join(op for op in ops if op not in ("parameter", "constant")))
for kind, name in re.findall(r"fusion\(.*?kind=(\w+), calls=%(\S+)", entry):
    body = text[text.index(f"%{name} "):].split("\n}")[0]
    inner = sorted(set(re.findall(r"= \S+ ([\w-]+)\(", body)) - {"parameter", "constant"})
    print(f"    {kind} fusion of {', '.join(inner)}")
least = x.nbytes * 2 + g.nbytes + b.nbytes                  # read x, g, b once; write once
print(f"bytes accessed {cost(compiled)['bytes'] / 2**20:.2f} MiB; one pass would move"
      f" {least / 2**20:.2f} MiB")
