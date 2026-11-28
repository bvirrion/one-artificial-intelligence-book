"""One add on one element, entered three ways: the Python operator, the ATen operator
called directly, and the same add with out= into a preallocated tensor. Laptop."""
import common  # noqa: F401
import torch
from calls import per_call_interleaved

K = 1000
x, y, out = torch.ones(1), torch.ones(1), torch.empty(1)
aten_add = torch.ops.aten.add.Tensor


def loop(fn):
    def run():
        for _ in range(K):
            fn()
    return run


ways = {"x + y": lambda: x + y, "torch.ops.aten.add.Tensor": lambda: aten_add(x, y),
        "torch.add(x, y, out=out)": lambda: torch.add(x, y, out=out)}
for name, s in per_call_interleaved({k: loop(f) for k, f in ways.items()}, k=K).items():
    print(f"{name:26s} {1e6 * s:5.2f} us")
