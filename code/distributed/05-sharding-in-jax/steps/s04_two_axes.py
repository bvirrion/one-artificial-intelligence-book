import os

os.sched_setaffinity(0, {0})  # one core for the whole process: the devices below share it
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"  # read when jax starts
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

mesh = Mesh(np.array(jax.devices()), ("x",))
a = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)


def span(s, n):
    return f"{s.start or 0}:{n if s.stop is None else s.stop}"


def show(mesh, spec):
    x = jax.device_put(a, NamedSharding(mesh, spec))
    print(f"{spec} on mesh {dict(mesh.shape)}")
    for s in x.addressable_shards:
        print(f"  device {s.device.id}: shape {s.data.shape}, rows {span(s.index[0], 8)}, cols {span(s.index[1], 12)}")


grid = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "model"))
print(grid.devices)
show(grid, P("data", "model"))
show(grid, P("data", None))
