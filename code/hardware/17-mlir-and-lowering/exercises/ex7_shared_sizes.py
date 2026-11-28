"""s07's transpose kernel at tile sizes 16 to 256: the shared memory its layout conversion
takes, against the 48 KiB a block gets by default and the 163 KiB an sm_80 block can have."""
import common  # noqa: F401
from lowering import compile_for_a100
from s07_layout_conversion import SIGNATURE, transpose_kernel

for b in (16, 32, 64, 128, 256):
    try:
        k = compile_for_a100(transpose_kernel, SIGNATURE, {"B": b}, num_warps=4)
        shared = k.metadata.shared
        where = ("over 163 KiB" if shared > 163 * 1024 else
                 "over 48 KiB" if shared > 48 * 1024 else "within 48 KiB")
        print(f"B {b:3d}: tile {b * b * 4 // 1024:4d} KiB, shared {shared // 1024:4d} KiB, {where}")
    except Exception as err:                     # Triton refuses what cannot fit
        print(f"B {b:3d}: {type(err).__name__}: {str(err).splitlines()[0][:70]}")
