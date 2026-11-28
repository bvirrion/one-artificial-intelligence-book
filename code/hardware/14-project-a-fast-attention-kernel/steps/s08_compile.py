"""s03's kernel compiled by Triton for compute capability 8.0, with no GPU, at six
sizes: what each claims from the device. A thread has at most 255 registers; what
does not fit spills to a stack in local memory, which cuobjdump reports as STACK.
Compiled with chapter 10's helper, never run. d = 32, BASE's head size, then 128."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "10-triton" / "steps"))
from compiled import compile_for_a100, resources  # noqa: E402  (before triton)
from s03_causal import attention_kernel  # noqa: E402

SIGNATURE = {"q_ptr": "*fp32", "k_ptr": "*fp32", "v_ptr": "*fp32", "o_ptr": "*fp32",
             "stride_h": "i32", "stride_t": "i32", "T": "i32", "scale": "fp32",
             "BLOCK_M": "constexpr", "BLOCK_N": "constexpr", "D": "constexpr"}
LIMIT = 163 * 1024                       # shared memory a block may have on sm_80
SIZES = ((32, 32, 32, 4, 2), (32, 64, 64, 4, 2), (32, 128, 64, 4, 2),
         (32, 128, 128, 4, 2), (32, 256, 128, 4, 2),
         (128, 128, 128, 8, 3))          # d, two tile sizes, warps, stages

if __name__ == "__main__":
    for d, bm, bn, warps, stages in SIZES:
        sizes = {"BLOCK_M": bm, "BLOCK_N": bn, "D": d}
        k = compile_for_a100(attention_kernel, SIGNATURE, sizes, num_warps=warps,
                             num_stages=stages)
        r = resources(k)
        fits = "fits" if k.metadata.shared <= LIMIT else "TOO BIG"
        print(f"d {d:3d}, {bm:3d} x {bn:3d}, {warps} warps {stages} stages:"
              f" {r['REG']:3d} registers, {r['STACK']:4d} B stack,"
              f" {k.metadata.shared / 1024:5.1f} KiB shared, {fits}")
