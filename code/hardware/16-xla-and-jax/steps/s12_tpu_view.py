"""The precision argument of a matrix product, DEFAULT and HIGHEST: what the lowered program
records, what XLA's CPU backend compiles, and whether the results differ here. The layout
XLA chose for each array is printed after its shape."""
import re

import jax
import jax.numpy as jnp
from jax import lax
from xla import hlo

a = jax.random.normal(jax.random.key(0), (256, 256))
b = jax.random.normal(jax.random.key(1), (256, 256))
results = {}
for p in (lax.Precision.DEFAULT, lax.Precision.HIGHEST):
    f = jax.jit(lambda a, b, p=p: jnp.dot(a, b, precision=p))
    lowered = f.lower(a, b)
    record = re.search(r"precision = \[[^\]]*\]", lowered.as_text()).group(0)
    dot = next(line for line in hlo(lowered.compile()).splitlines() if " dot(" in line)
    print(f"{p.name}:")
    print(f"  StableHLO: dot_general ... {record}")
    kept = re.search(r"operand_precision=\S+", dot)
    shape = dot.split("= ")[1].split(" dot(")[0]
    print(f"  HLO: {shape} dot, {kept.group(0) if kept else 'no operand_precision'}")
    results[p.name] = f(a, b)
same = bool(jnp.array_equal(results["DEFAULT"], results["HIGHEST"]))
print(f"results bit for bit equal on this CPU: {same}")
