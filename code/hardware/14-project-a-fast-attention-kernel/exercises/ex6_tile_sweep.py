"""s03's kernel compiled for compute capability 8.0 at every pair of tile sizes from 32 to 256,
d = 32, 4 warps, 2 stages: the registers, the local memory (spills) and the shared memory of
each. Compiled, never run; about a minute."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE.parent / "10-triton" / "steps"))
from compiled import compile_for_a100, resources  # noqa: E402  (before triton is imported)
from s03_causal import attention_kernel  # noqa: E402
from s08_compile import SIGNATURE  # noqa: E402

for bm in (32, 64, 128, 256):
    for bn in (32, 64, 128, 256):
        k = compile_for_a100(attention_kernel, SIGNATURE, {"BLOCK_M": bm, "BLOCK_N": bn, "D": 32},
                             num_warps=4, num_stages=2)
        r = resources(k)
        print(f"tiles {bm:3d} x {bn:3d}: {r['REG']:3d} registers, {r['STACK']:5d} B stack,"
              f" {k.metadata.shared / 1024:5.1f} KiB shared")
