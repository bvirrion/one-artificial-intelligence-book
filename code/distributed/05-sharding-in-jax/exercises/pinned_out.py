"""Exercise: the batch split by features, as in the hidden move, with outputs fixed so that the weights stay whole."""
import contextlib
import io
import os
from pathlib import Path

os.sched_setaffinity(0, {0})
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
from jax.sharding import NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

source = (Path(__file__).resolve().parents[1] / "steps" / "s08_data_map.py").read_text(encoding="utf8")
space = {"__name__": "s08"}
with contextlib.redirect_stdout(io.StringIO()):  # the model and its helpers; the one-device run prints nothing here
    exec(compile(source[: source.index("replicated = {")], "s08", "exec"), space)
put, collectives, nbytes, update = (space[k] for k in ("put", "collectives", "nbytes", "update"))
mesh, x, y = space["mesh"], space["x"], space["y"]
whole = NamedSharding(mesh, P())
replicated = {k: put(w, P()) for k, w in space["params"].items()}
by_feature, y_rows = put(x, P(None, "x")), put(y, P("x", None))


free = jax.jit(update)
kept = jax.jit(update, out_shardings=(whole, whole))
for name, f in [("free outputs", free), ("outputs fixed whole", kept)]:
    p = replicated
    for i in range(2):
        found = collectives(f, p, by_feature, y_rows)
        print(f"{name}, step {i + 1}: W1 in as {p['w1'].sharding.spec}, {nbytes(found):,} bytes:",
              ", ".join(f"{k} {s}" for k, s, _ in found))
        p, _ = f(p, by_feature, y_rows)
print(f"data map, for comparison: {nbytes(collectives(free, replicated, put(x, P('x', None)), y_rows)):,} bytes")
