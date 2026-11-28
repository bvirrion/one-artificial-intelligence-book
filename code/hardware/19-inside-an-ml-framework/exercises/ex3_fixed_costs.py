"""The fixed cost of a call for six operators on 1 element, interleaved, on the laptop."""
import common  # noqa: F401
import torch
from calls import per_call_interleaved

K = 1000
x, y, m = torch.ones(1), torch.ones(1), torch.ones(2, 2)


def loop(fn):
    def run():
        for _ in range(K):
            fn()
    return run


ops = {"x + y": lambda: x + y, "x * y": lambda: x * y, "x.sum()": lambda: x.sum(),
       "x.relu()": lambda: x.relu(), "m @ m": lambda: m @ m,
       "torch.cat": lambda: torch.cat([x, y])}
for name, s in per_call_interleaved({k: loop(f) for k, f in ops.items()}, k=K).items():
    print(f"{name:10s} {1e6 * s:5.2f} us")
