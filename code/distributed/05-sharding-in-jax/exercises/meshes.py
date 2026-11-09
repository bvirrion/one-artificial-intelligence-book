"""Exercise: the chapter's two-layer model on eight virtual devices, for each data x model mesh, at two batch sizes.

Prints the bytes in the results of the compiled step's collectives, and the bytes one device receives in a ring
(2 (g - 1) / g of an all-reduce over g devices). Nothing is run but the compiler.
"""
import math
import os
import re

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

D, H, LR = 16, 64, 0.1


def loss(p, x, y):
    h = jnp.tanh(x @ p["w1"] + p["b1"])
    return jnp.mean((h @ p["w2"] - y) ** 2)


def update(p, x, y):
    value, grads = jax.value_and_grad(loss)(p, x, y)
    return jax.tree.map(lambda w, g: w - LR * g, p, grads), value


def group_size(line):
    m = re.search(r"replica_groups=\[(\d+),(\d+)\]", line) or re.search(r"replica_groups=\{(\{[\d,]*\})", line)
    return int(m.group(2)) if m.lastindex == 2 else m.group(1).count(",") + 1


def cost(data, model, n):
    grid = Mesh(np.array(jax.devices()).reshape(data, model), ("data", "model"))

    def put(a, *spec):
        return jax.device_put(a, NamedSharding(grid, P(*spec)))
    p = {"w1": put(jnp.ones((D, H)), None, "model"), "b1": put(jnp.ones(H), "model"),
         "w2": put(jnp.ones((H, 1)), "model", None)}
    x, y = put(jnp.ones((n, D)), "data", None), put(jnp.ones((n, 1)), "data", None)
    text = jax.jit(update).lower(p, x, y).compile().as_text()
    results = received = 0
    for line in text.splitlines():
        if m := re.search(r" = f32\[([\d,]*)\]\S* all-reduce\(", line):
            size = 4 * math.prod(int(k) for k in m.group(1).split(",") if k)
            g = group_size(line)
            results += size
            received += 2 * (g - 1) * size // g
    return results, received


print("mesh (data x model)   batch 256: results, received   batch 4096: results, received")
for data, model in [(8, 1), (4, 2), (2, 4), (1, 8)]:
    small, large = cost(data, model, 256), cost(data, model, 4096)
    print(f"  {data} x {model}            {small[0]:8,d}  {small[1]:8,d}          {large[0]:8,d}  {large[1]:8,d}")
