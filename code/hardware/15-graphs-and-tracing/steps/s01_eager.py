"""BASE's first block run eagerly, one forward, under a mode that sees every call reaching
torch's function layer: each is dispatched by Python, one at a time, as the line runs."""
from collections import Counter

import torch
from graphs import block
from torch.overrides import TorchFunctionMode


class Log(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls[getattr(func, "__name__", str(func))] += 1
        return func(*args, **(kwargs or {}))


if __name__ == "__main__":
    model = block()
    x = torch.randn(8, 128, 128)
    with torch.no_grad(), Log() as log:
        model(x)
    print(f"one block, one forward: {sum(log.calls.values())} calls of {len(log.calls)} kinds")
    for name, n in log.calls.most_common():
        print(f"  {name:22s} {n}")
