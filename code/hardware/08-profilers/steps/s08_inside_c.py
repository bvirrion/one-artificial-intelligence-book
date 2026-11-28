"""A layer of four torch operators on one line, seen by our sampler and by torch.profiler. The
sampler sees Python frames only: the whole layer is one line of one function. torch.profiler
records the operators inside it."""
import sys

import torch
from lab.timing import profile_table
from sampler import Sampler

torch.set_num_threads(1)
g = torch.Generator().manual_seed(0)
X, W = torch.randn(1024, 1024, generator=g), torch.randn(1024, 1024, generator=g)


def layer():
    return torch.nn.functional.gelu(X @ W).softmax(dim=-1).sum()


sys.setswitchinterval(1e-4)
with Sampler(period=0.001) as sampler:
    for _ in range(30):
        layer()
counts = sampler.flat(inside="layer")
print(f"sampler: {sum(counts.values())} samples, all in {sorted(counts)}")
rows = profile_table(layer, steps=10, warmup=2)
total = sum(r["self_s"] for r in rows)
for r in sorted(rows, key=lambda r: r["name"]):
    if r["name"] in ("aten::mm", "aten::gelu", "aten::_softmax", "aten::sum"):
        print(f"torch.profiler: {r['name']:20s} {r['self_s'] / total:6.1%}")
