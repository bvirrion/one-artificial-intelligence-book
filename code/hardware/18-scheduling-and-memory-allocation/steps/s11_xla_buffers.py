"""Chapter 16's XLA plans memory too. A 4-block MLP in JAX: the unfused jaxpr's tensors in
our first-fit arena, against the temporary buffers in XLA's buffer assignment."""
import os
import re
import tempfile

TMP = tempfile.TemporaryDirectory()
DUMP = TMP.name
os.environ["XLA_FLAGS"] = f"--xla_dump_to={DUMP}"
import jax  # noqa: E402  (after XLA_FLAGS)
import jax.numpy as jnp  # noqa: E402
from jax.extend.core import Var  # noqa: E402
from liveness import Node, live_bytes  # noqa: E402
from s10_arena import first_fit  # noqa: E402


def mlp(params, x):
    for up, down in params:
        x = x + jax.nn.gelu(x @ up) @ down
    return x


key = jax.random.PRNGKey(0)
params = [(jax.random.normal(key, (256, 1024)), jax.random.normal(key, (1024, 256)))] * 4
x = jnp.ones((64, 256))
jaxpr = jax.make_jaxpr(mlp)(params, x).jaxpr
graph, names = {"x": Node(x.nbytes)}, {jaxpr.invars[-1]: "x"}
for i, eqn in enumerate(jaxpr.eqns):            # one tensor per equation, the jaxpr's order
    names[eqn.outvars[0]] = f"{eqn.primitive.name}{i}"
    inputs = tuple(names[v] for v in eqn.invars if isinstance(v, Var) and v in names)
    graph[f"{eqn.primitive.name}{i}"] = Node(eqn.outvars[0].aval.size * 4, inputs)
keep = (names[jaxpr.outvars[0]],)
order = tuple(graph)
total = sum(n.nbytes for n in graph.values())
print(f"jaxpr: {len(jaxpr.eqns)} equations; sum of sizes {total // 1024} KiB, peak live "
      f"{max(live_bytes(graph, order, keep)) // 1024} KiB, "
      f"first-fit arena {first_fit(graph, order, keep)[1] // 1024} KiB")
compiled = jax.jit(mlp).lower(params, x).compile()
report = next(f for f in os.listdir(DUMP) if "jit_mlp" in f and f.endswith("assignment.txt"))
text = open(os.path.join(DUMP, report)).read()
sequence = text.split("InstructionSequence:")[1].split("BufferLiveRange:")[0].split()
ops = [s.split(":")[1] for s in sequence if not s.split(":")[1].startswith("Arg")]
temp = re.search(r"size (\d+), preallocated-temp:\n((?: value:.*\n)+)", text)
print(f"XLA: {len(ops)} operations after fusion; temporaries "
      f"{compiled.memory_analysis().temp_size_in_bytes // 1024} KiB in one allocation:")
for name, size, offset in re.findall(r"<\d+ (\S+) @0> \(size=(\d+),offset=(\d+)\)", temp[2]):
    print(f"  {name:28s} {int(size) // 1024:4d} KiB at offset {int(offset) // 1024:4d} KiB")
TMP.cleanup()
