"""s01's add compiled for compute capability 8.0 at tiles of 128 to 4,096 and 4 warps: registers
a thread, and the elements each of the 128 threads handles. Compiled, not run."""
import common  # noqa: F401
from compiled import compile_for_a100, resources  # before triton
from s01_add import add_kernel

SIG = {"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"}
for block in (128, 256, 1024, 4096):
    k = compile_for_a100(add_kernel, SIG, {"BLOCK": block}, num_warps=4)
    r = resources(k)
    per_thread = block // (k.metadata.num_warps * 32)
    print(f"tile {block:4d}: {r['REG']:3d} registers, {r['LOCAL']} B local,"
          f" {per_thread:2d} elements a thread")
