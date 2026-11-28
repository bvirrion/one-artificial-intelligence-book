"""XLA's CPU backend asked to prefer 128-bit, 256-bit and 512-bit vectors for s10's function:
the vector types in the optimised LLVM IR for each, on this laptop's CPU."""
import collections
import os
import re
import shutil
import subprocess
import sys
import tempfile

CHILD = """
import jax, jax.numpy as jnp
jax.jit(lambda x: jax.nn.gelu(x).sum())(jnp.ones((1024, 1024))).block_until_ready()
"""
features = open("/proc/cpuinfo", encoding="utf8").read().split("flags")[1].split("\n")[0]
print("this CPU:", " ".join(sorted(f for f in features.split() if f.startswith("avx"))[:4]))
for width in (128, 256, 512):
    dump = tempfile.mkdtemp(prefix="xla-dump-")
    env = dict(os.environ, XLA_FLAGS=f"--xla_dump_to={dump} --xla_cpu_prefer_vector_width={width}")
    subprocess.run([sys.executable, "-c", CHILD], env=env, check=True)
    name = next(f for f in os.listdir(dump) if f.endswith("part_00.ir-with-opt.ll"))
    text = open(os.path.join(dump, name), encoding="utf8").read()
    found = collections.Counter(re.findall(r"<(\d+) x float>", text))
    print(f"prefer {width} bits: " + ", ".join(f"<{n} x float> {c}" for n, c in
                                                sorted(found.items(), key=lambda x: int(x[0]))))
    shutil.rmtree(dump)
