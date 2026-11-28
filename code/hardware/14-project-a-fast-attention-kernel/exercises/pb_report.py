"""The kernel's report. The tile chosen by the traffic model among those that compile for
compute capability 8.0 without spilling and within 163 KiB of shared memory (d = 32, 4 warps,
2 stages), then the counted traffic of lab.gpt's lines and of the kernel at that tile and at
32 x 32, for BASE's 4 heads, at T from 128 to 2,048. Compiled and counted, never timed."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE.parent / "10-triton" / "steps"))
from compiled import compile_for_a100, resources  # noqa: E402  (before triton is imported)
from s03_causal import attention_kernel  # noqa: E402
from s06_count import kernel_bytes  # noqa: E402
from s07_default_traffic import Traffic, gpt_lines  # noqa: E402
from s08_compile import LIMIT, SIGNATURE  # noqa: E402

torch.set_num_threads(1)
heads, d = 4, 32
ok = []
for bm, bn in ((32, 32), (64, 32), (64, 64), (128, 64), (128, 128), (256, 64), (256, 128)):
    k = compile_for_a100(attention_kernel, SIGNATURE, {"BLOCK_M": bm, "BLOCK_N": bn, "D": d},
                         num_warps=4, num_stages=2)
    r = resources(k)
    good = r["STACK"] == 0 and k.metadata.shared <= LIMIT
    print(f"tiles {bm:3d} x {bn:3d}: {r['REG']:3d} registers, {r['STACK']:5d} B stack,"
          f" {k.metadata.shared / 1024:5.1f} KiB shared, {'usable' if good else 'rejected'}")
    if good:
        ok.append((kernel_bytes(2048, d, bm, bn, heads), bm, bn))
_, bm, bn = min(ok)
print(f"chosen: {bm} x {bn}, the fewest bytes at T = 2,048 among the usable tiles")
for T in (128, 256, 512, 1024, 2048):
    q, k, v = torch.randn(3, heads, T, d).unbind(0)
    with Traffic() as count:
        gpt_lines(q, k, v)
    small, chosen = kernel_bytes(T, d, heads=heads), kernel_bytes(T, d, bm, bn, heads)
    print(f"T {T:4d}: lab.gpt {count.bytes / 2**20:7.1f} MiB; kernel 32 x 32 ratio"
          f" {count.bytes / small:5.1f}, {bm} x {bn} ratio {count.bytes / chosen:5.1f}")
