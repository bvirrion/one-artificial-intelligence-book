"""Exercise: A (8 x 12) split by columns times a whole B (12 x w). Gather A, or add the products of the slices?"""
import os
import re

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

mesh = Mesh(np.array(jax.devices()), ("x",))
cols = NamedSharding(mesh, P(None, "x"))


def chosen(f, *args):
    text = f.lower(*args).compile().as_text()
    found = re.finditer(r" = (f32\[[\d,]*\])\S* (all-gather|all-reduce)\(", text)
    return [m.group(2) + " " + m.group(1) for m in found]


a = jax.device_put(jnp.ones((8, 12)), cols)
product = jax.jit(lambda a, b: a @ b)
for w in (64, 16, 12, 8, 6, 4, 1):
    b = jnp.ones((12, w))  # not yet placed: jit may choose where it goes
    whole = jax.device_put(b, NamedSharding(mesh, P()))  # placed whole on every device
    print(f"w = {w:2d}: B not placed {chosen(product, a, b)}, output {product(a, b).sharding.spec}; "
          f"B whole {chosen(product, a, whole)}, output {product(a, whole).sharding.spec}")
b = jnp.ones((12, 64))
print("B not placed: on", b.sharding.device_set, "committed", b.committed,
      "; the program asks for it as", product.lower(a, b).compile().input_shardings[0][1].spec)
