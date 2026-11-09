"""Exercise: a dimension of 6 on four devices: given to device_put, constrained inside jit, asked of jit's output."""
import os

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

rows = NamedSharding(Mesh(np.array(jax.devices()), ("x",)), P("x", None))
x = jnp.arange(24.0).reshape(6, 4)

try:
    jax.device_put(x, rows)
except ValueError as error:
    print("device_put:", str(error).split("which implies that ")[1].split(" (full")[0])

inside = jax.jit(lambda a: jax.lax.with_sharding_constraint(a * 2, rows).sum(0))
print("constrained inside jit:", inside(x), "expected", (x * 2).sum(0))
for line in inside.lower(x).compile().as_text().splitlines():
    if " pad(" in line or " dynamic-slice(" in line or " compare(" in line:
        print("  ", line.split(", metadata")[0].strip())

out = jax.jit(lambda a: jax.lax.with_sharding_constraint(a * 2, rows))(x)
print("constrained as the output:", out.sharding.spec, [s.data.shape for s in out.addressable_shards])
try:
    jax.jit(lambda a: a * 2, out_shardings=rows)(x)
except ValueError as error:
    print("out_shardings:", str(error).split("which implies that ")[1].split(" (full")[0])
