"""XLA_FLAGS that dump the module after every pass that changed it: the passes of XLA's CPU
backend that left a mark on s01's function, each with the pipeline it belongs to."""
import os
import re
import shutil
import tempfile

DUMP = tempfile.mkdtemp(prefix="xla-passes-")
os.environ["XLA_FLAGS"] = f"--xla_dump_to={DUMP} --xla_dump_hlo_pass_re=.*"

import common  # noqa: E402,F401
import jax  # noqa: E402
from xla import X, gelu_sum  # noqa: E402

jax.jit(gelu_sum)(X).block_until_ready()
dumps = sorted(f for f in os.listdir(DUMP) if "gelu_sum" in f and ".after_" in f)
changed = []
for name in dumps:
    found = re.search(r"\.\d{4}\.(.+?)\.after_(.+?)(?:\.before_|\.txt)", name)
    if found and found.group(2) != "pipeline-start":
        changed.append(f"{found.group(2)} ({found.group(1)})")
print(f"{len(dumps)} snapshots; passes that changed the module, in order:")
for p in changed:
    print("  " + p)
shutil.rmtree(DUMP)
