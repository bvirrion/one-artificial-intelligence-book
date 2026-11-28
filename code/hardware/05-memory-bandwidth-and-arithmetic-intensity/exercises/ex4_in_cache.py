"""Four kernels of s07 on 32 Mi floats (from DRAM) and on 64 Ki floats (256 KiB, in L2): the
time per element. A kernel that waits on memory gets much faster when its data is in a cache."""
import torch
from lab.timing import measure

torch.set_num_threads(1)
w, z = torch.ones(1024), torch.zeros(1024)


def kernels(n):
    x, b, y = torch.randn(n), torch.randn(n), torch.empty(n)
    rows, mean, rstd = x.view(-1, 1024), torch.empty(n // 1024, 1), torch.empty(n // 1024, 1)
    return {
        "triad": lambda: torch.add(b, x, alpha=3.0, out=y),
        "GELU": lambda: torch.ops.aten.gelu.out(x, out=y),
        "softmax": lambda: torch.ops.aten._softmax.out(rows, -1, False, out=y.view(-1, 1024)),
        "LayerNorm": lambda: torch.ops.aten.native_layer_norm.out(
            rows, [1024], w, z, 1e-5, out0=y.view(-1, 1024), out1=mean, out2=rstd),
    }


print(f"{'kernel':10s} {'DRAM ns/element':>16s} {'L2 ns/element':>14s} {'DRAM / L2':>10s}")
times = {}
for n in (2**25, 2**16):
    for name, call in kernels(n).items():
        t = measure(call, repeat=10 if n > 2**20 else 200, warmup=3).median
        times.setdefault(name, []).append(t / n * 1e9)
for name, (dram, l2) in times.items():
    print(f"{name:10s} {dram:16.3f} {l2:14.3f} {dram / l2:10.1f}")
