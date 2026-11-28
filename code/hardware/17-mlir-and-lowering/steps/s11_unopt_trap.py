"""A check someone wrote: did XLA vectorise the GELU? It opens the first
LLVM IR file of the dump in sorted order and looks for vector types. That file is the
unoptimised one."""
import os
import re
import shutil
import tempfile

DUMP = tempfile.mkdtemp(prefix="xla-dump-")
os.environ["XLA_FLAGS"] = f"--xla_dump_to={DUMP}"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.jit(lambda x: jax.nn.gelu(x).sum())(jnp.ones((1024, 1024))).block_until_ready()
first = sorted(f for f in os.listdir(DUMP) if "part_00" in f and f.endswith(".ll"))[0]
text = open(os.path.join(DUMP, first), encoding="utf8").read()
read = re.sub(r"module_\d+", "module_N", first)
print(f"read {read}")
vectorised = re.search(r"<\d+ x float>", text) is not None
print("vectorised" if vectorised else "verdict: XLA did not vectorise the GELU")
shutil.rmtree(DUMP)
