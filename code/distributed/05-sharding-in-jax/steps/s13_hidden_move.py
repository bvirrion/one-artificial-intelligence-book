import math
import os
import re
import textwrap

os.sched_setaffinity(0, {0})  # one core for the whole process: the devices below share it
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"  # read when jax starts
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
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


N, D, H, LR, STEPS = 256, 16, 64, 0.1, 300
kx, kt, k1, k2 = jax.random.split(jax.random.key(0), 4)
x = jax.random.normal(kx, (N, D))
y = jnp.sin(x @ jax.random.normal(kt, (D, 1)) / 4)  # what the model must learn
params = {"w1": jax.random.normal(k1, (D, H)) / 4, "b1": jnp.zeros(H), "w2": jax.random.normal(k2, (H, 1)) / 8}


def loss(p, x, y):
    h = jnp.tanh(x @ p["w1"] + p["b1"])
    return jnp.mean((h @ p["w2"] - y) ** 2)


def update(p, x, y):
    value, grads = jax.value_and_grad(loss)(p, x, y)
    return jax.tree.map(lambda w, g: w - LR * g, p, grads), value


step = jax.jit(update)


def train(p, x, y):
    for _ in range(STEPS):
        p, value = jax.block_until_ready(step(p, x, y))  # one step at a time: see the text
    return float(value)


target = train(params, x, y)
print(f"one device: loss {target:.6f} after {STEPS} steps, {len(collectives(step, params, x, y))} collectives")


def nbytes(found):
    return sum(4 * math.prod(int(n) for n in dims.split(",") if n)
               for _, shape, _ in found for dims in re.findall(r"f32\[([\d,]*)\]", shape))


def report(name, p, x, y):
    found = collectives(step, p, x, y)
    print(f"{name}: {nbytes(found):,} bytes in the collectives' results")
    for kind, shape, groups in found:
        print(f"  {kind} {shape} over {groups}")
    value = train(p, x, y)
    print(f"  loss {value:.6f}, {abs(value - target):.1e} from one device")


replicated = {k: put(w, P()) for k, w in params.items()}
rows = NamedSharding(mesh, P("x", None))
by_feature, y_rows = put(x, P(None, "x")), put(y, P("x", None))  # a loader that split x along the other axis
report("data map, batch split by feature", replicated, by_feature, y_rows)
after, _ = step(replicated, by_feature, y_rows)
print(f"after one step W1 is held as {after['w1'].sharding.spec}, and the program of the other "
      f"{STEPS - 1} steps moves {nbytes(collectives(step, after, by_feature, y_rows)):,} bytes")
with jax.transfer_guard("disallow"):
    jax.block_until_ready(step(after, by_feature, y_rows))
print("transfer_guard('disallow'): no error")
pinned = jax.jit(update, in_shardings=(NamedSharding(mesh, P()), rows, rows))
try:
    pinned(replicated, by_feature, y_rows)
except ValueError as error:
    print(textwrap.fill(f"ValueError: {str(error).split('. Got')[0]}", 110))
