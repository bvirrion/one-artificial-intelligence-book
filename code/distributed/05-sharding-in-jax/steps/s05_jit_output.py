import os

os.sched_setaffinity(0, {0})  # one core for the whole process: the devices below share it
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"  # read when jax starts
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

mesh = Mesh(np.array(jax.devices()), ("x",))


def put(x, spec):
    return jax.device_put(x, NamedSharding(mesh, spec))


product = jax.jit(lambda a, b: a @ b)
a, b = np.ones((8, 12), np.float32), np.ones((12, 16), np.float32)
for sa, sb in [(P("x", None), P()), (P(None, "x"), P("x", None)), (P(None, "x"), P())]:
    c = product(put(a, sa), put(b, sb))
    print(f"{sa} @ {sb} -> {c.sharding.spec}, shards {c.addressable_shards[0].data.shape}")
