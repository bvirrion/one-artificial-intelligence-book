"""Two kernels on one core of this laptop: a GELU over 64 million floats and a 1,024 by 1,024
matrix product. The time of each, its FLOPs by lab.accounting's rules, the bytes it moves."""
import torch
from lab.timing import measure

torch.set_num_threads(1)
x, y = torch.randn(64 * 2**20), torch.empty(64 * 2**20)  # 256 MiB each
a, b, c = torch.randn(1024, 1024), torch.randn(1024, 1024), torch.empty(1024, 1024)
KERNELS = {  # name: (call, FLOPs, bytes it must read and write at least once)
    "GELU": (lambda: torch.ops.aten.gelu.out(x, out=y), x.numel(), 8 * x.numel()),
    "matmul": (lambda: torch.mm(a, b, out=c), 2 * 1024**3, 3 * 4 * 1024**2),
}
for name, (call, flops, nbytes) in KERNELS.items():
    t = measure(call, repeat=10, warmup=2)
    print(f"{name:7s} {t.median * 1e3:6.1f} ms  {flops / 1e9:5.2f} GFLOP  "
          f"{nbytes / 1e6:6.1f} MB  {flops / nbytes:7.3f} FLOP/byte  "
          f"{flops / t.median / 1e9:6.1f} GFLOP/s  {nbytes / t.median / 1e9:5.1f} GB/s")
