"""What the out= form of LayerNorm runs, from the profiler: the operators and their calls for
three calls on 32 Mi floats, and the time of a fresh 128 MiB tensor first written."""
import torch
from lab.timing import measure, profile_table

torch.set_num_threads(1)
n = 2**25
x, y = torch.randn(n), torch.empty(n)
rows, w, z = x.view(-1, 1024), torch.ones(1024), torch.zeros(1024)
mean, rstd = torch.empty(n // 1024, 1), torch.empty(n // 1024, 1)


def layer_norm_out():
    torch.ops.aten.native_layer_norm.out(rows, [1024], w, z, 1e-5, out0=y.view(-1, 1024),
                                         out1=mean, out2=rstd)


table = profile_table(layer_norm_out, steps=3)
for r in sorted(table, key=lambda r: r["name"]):
    print(f"{r['name']:24s} {r['calls']:3d} calls")
fresh = measure(lambda: torch.empty(n).fill_(1.0), repeat=10, warmup=2).median
again = measure(lambda: y.fill_(1.0), repeat=10, warmup=2).median
print(f"fill a fresh 128 MiB tensor {fresh * 1e3:5.1f} ms, "
      f"fill an existing one {again * 1e3:5.1f} ms")
