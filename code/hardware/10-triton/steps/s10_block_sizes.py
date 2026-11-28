"""s07's matmul compiled for compute capability 8.0 at four tile sizes and pipeline depths: the
registers, spill stack and shared memory each claims, and the shared memory checked against
(stages - 1) copies of one A tile and one B tile in float32."""
from compiled import compile_for_a100, resources  # first: before triton is imported
from s07_matmul import matmul_kernel

SIGNATURE = {"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32", "M": "i32", "N": "i32",
             "K": "i32", "sam": "i32", "sak": "i32", "sbk": "i32", "sbn": "i32", "scm": "i32",
             "scn": "i32", "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"}
LIMIT = 163 * 1024                              # shared memory per block on sm_80, with opt-in

for bm, bn, bk, warps, stages in ((32, 32, 16, 4, 2), (64, 64, 32, 4, 3),
                                  (128, 128, 32, 8, 3), (256, 256, 64, 8, 4)):
    k = compile_for_a100(matmul_kernel, SIGNATURE, {"BM": bm, "BN": bn, "BK": bk},
                         num_warps=warps, num_stages=stages)
    r = resources(k)
    copies = (stages - 1) * (bm * bk + bk * bn) * 4 == k.metadata.shared
    fits = "fits" if k.metadata.shared <= LIMIT else "EXCEEDS 163 KiB"
    print(f"{bm:3d}x{bn:3d}x{bk:2d} {warps} warps {stages} stages: {r['REG']:3d} registers,"
          f" {r['STACK']:4d} B stack, {k.metadata.shared / 1024:5.1f} KiB shared"
          f" (= stages-1 copies: {copies}), {fits}")
print("dot inputs on this target default to:", k.metadata.default_dot_input_precision)
