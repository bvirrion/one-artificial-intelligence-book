"""XLA on this CPU, followed to the end: the LLVM IR it generates for chapter 16's GELU and
sum, before and after LLVM's optimisations, and the vector types each one uses. The
optimised IR is what becomes machine code."""
import os
import re
import shutil
import tempfile

DUMP = tempfile.mkdtemp(prefix="xla-dump-")
os.environ["XLA_FLAGS"] = f"--xla_dump_to={DUMP}"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.jit(lambda x: jax.nn.gelu(x).sum())(jnp.ones((1024, 1024))).block_until_ready()
for stage in ("ir-no-opt", "ir-with-opt"):
    name = next(f for f in os.listdir(DUMP) if f.endswith(f"part_00.{stage}.ll"))
    text = open(os.path.join(DUMP, name), encoding="utf8").read()
    vectors = sorted(set(re.findall(r"<(\d+) x float>", text)), key=int)
    uses = {v: text.count(f"<{v} x float>") for v in vectors}
    calls = sorted(set(re.findall(r"@(llvm\.[\w.]+|__xla_\w+|tanhf\w*)", text)))
    print(f"{stage:11s}: {len(text.splitlines()):3d} lines; vector types {uses or 'none'}")
    print(f"{'':13s}calls {calls}")
shutil.rmtree(DUMP)
