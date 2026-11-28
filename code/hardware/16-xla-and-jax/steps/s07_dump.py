"""XLA_FLAGS=--xla_dump_to: the files XLA writes for one compilation, before and after its
passes, and the buffer assignment report's summary: how much memory the program needs."""
import os
import re
import shutil
import tempfile

DUMP = tempfile.mkdtemp(prefix="xla-dump-")
os.environ["XLA_FLAGS"] = f"--xla_dump_to={DUMP}"      # read when the backend starts

import jax  # noqa: E402
from xla import X, gelu_sum  # noqa: E402

jax.jit(gelu_sum)(X).block_until_ready()
files = sorted(f for f in os.listdir(DUMP) if "gelu_sum" in f)
for name in files:
    print("  " + re.sub(r"module_\d+", "module_N", name))
report = next(f for f in files if f.endswith("buffer-assignment.txt"))
lines = open(os.path.join(DUMP, report), encoding="utf8").read().splitlines()
print("buffer assignment:", [line for line in lines if line.startswith("Total bytes used")])
print(f"allocations: {sum(line.startswith('allocation ') for line in lines)}")
shutil.rmtree(DUMP)
