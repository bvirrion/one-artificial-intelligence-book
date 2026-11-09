"""Weekend problem: bytes each device receives for C = A B, n x n matrices, on a 1-D mesh of P and a 2-D mesh of
sqrt(P) x sqrt(P) (or a x b, with a the largest divisor of P not above sqrt(P), when P is not a square).

Counted from the programs XLA compiles: each P runs in its own process, since the device count is fixed when jax starts.
Usage: python square_root.py [P ...]   (default 4 16 64)
"""
import math
import os
import re
import subprocess
import sys

N = 256


def child(p):
    os.sched_setaffinity(0, {0})
    os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={p}"
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    def received(mesh, spec):
        s = NamedSharding(mesh, spec)
        a = jax.device_put(jnp.ones((N, N)), s)
        text = jax.jit(lambda a, b: a @ b, out_shardings=s).lower(a, a).compile().as_text()
        total, kinds = 0, []
        for line in text.splitlines():
            if m := re.search(r" = f32\[(\d+),(\d+)\]\S* (all-gather|all-reduce|all-to-all)\(", line):
                group = int(re.search(r"replica_groups=\[\d+,(\d+)\]", line).group(1))
                size = 4 * int(m.group(1)) * int(m.group(2))
                total += size * (group - 1) // group  # a device already holds 1/group of the result
                kinds.append(f"{m.group(3)} f32[{m.group(1)},{m.group(2)}] in groups of {group}")
        return total, kinds

    r = max(d for d in range(1, math.isqrt(p) + 1) if p % d == 0)
    one = received(Mesh(np.array(jax.devices()), ("x",)), P("x", None))
    two = received(Mesh(np.array(jax.devices()).reshape(r, p // r), ("a", "b")), P("a", "b"))
    print(p, r, one[0], two[0], "; ".join(one[1]), "|", "; ".join(two[1]))


def count(p):
    """(P, a, bytes received by a device on the 1-D mesh, on the a x P/a mesh, what each compiled to)."""
    out = subprocess.run([sys.executable, __file__, "--child", str(p)], capture_output=True, text=True, check=True,
                         env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout.split()
    return int(out[0]), int(out[1]), int(out[2]), int(out[3]), " ".join(out[4:])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        child(int(sys.argv[2]))
        sys.exit()
    print(f"C = A B with A, B and C {N} x {N} float32, each cut into P blocks; bytes a device receives")
    print("    P   mesh a x b  1-D mesh    2-D mesh   ratio  (P - 1) / (a + b - 2)")
    for p in [int(a) for a in sys.argv[1:]] or [4, 16, 64]:
        p, a, one, two, how = count(p)
        formula = (p - 1) / (a + p // a - 2)
        print(f"{p:5d}  {a:3d} x {p // a:<3d}  {one:10,d}  {two:10,d}  {one / two:6.2f}  {formula:6.2f}")
        print(f"       compiled to: {how}")
