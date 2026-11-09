import math
import os
import re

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
split = {"w1": put(params["w1"], P(None, "x")), "b1": put(params["b1"], P("x")), "w2": put(params["w2"], P("x", None))}
grid = Mesh(np.array(jax.devices()).reshape(2, 2), ("data", "model"))


def put2(x, spec):
    return jax.device_put(x, NamedSharding(grid, spec))


both = {"w1": put2(params["w1"], P(None, "model")), "b1": put2(params["b1"], P("model")),
        "w2": put2(params["w2"], P("model", None))}
report("both maps: batch split over data, weights over model", both, put2(x, P("data", None)), put2(y, P("data", None)))
