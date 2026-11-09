import os
import re

os.sched_setaffinity(0, {0})  # one core for the whole process: the devices below share it
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"  # read when jax starts
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

mesh = Mesh(np.array(jax.devices()), ("x",))


KINDS = "all-reduce|all-gather|reduce-scatter|all-to-all|collective-permute"


def collectives(f, *args):
    """(kind, result shape, device groups) of each collective in the program XLA compiles for these arguments."""
    found = []
    for line in f.lower(*args).compile().as_text().splitlines():
        if m := re.search(rf" = (.+?) ({KINDS})\(", line):
            groups = next((p[15:] for p in line.split(", ") if p.startswith("replica_groups=")), "")
            found.append((m.group(2), re.sub(r"\{[\d,]*\}", "", m.group(1)), groups))  # without layouts
    return sorted(found)


def put(x, spec):
    return jax.device_put(x, NamedSharding(mesh, spec))


product = jax.jit(lambda a, b: a @ b)
a, b = np.ones((8, 12), np.float32), np.ones((12, 16), np.float32)
for sa, sb in [(P("x", None), P()), (P(None, "x"), P("x", None)), (P(None, "x"), P())]:
    print(f"{sa} @ {sb}")
    for kind, shape, groups in collectives(product, put(a, sa), put(b, sb)):
        print(f"  {kind} {shape} over {groups}")
