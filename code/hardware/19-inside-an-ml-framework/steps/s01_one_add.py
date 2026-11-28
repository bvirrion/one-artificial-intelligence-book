"""Every ATen operator call under three lines of PyTorch, logged by a dispatch mode: the
place in the dispatcher where a mode sees calls, after autograd and before the kernel."""
import textwrap

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


class LogCalls(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(str(func))                  # e.g. aten.add.Tensor
        return func(*args, **(kwargs or {}))


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y = torch.ones(3), torch.ones(3)
    w = torch.ones(3, requires_grad=True)
    layer = nn.Linear(4, 2)
    for label, run in (("x + y", lambda: x + y), ("(w * 2).sum().backward()",
                                                  lambda: (w * 2).sum().backward()),
                       ("layer(torch.ones(5, 4))", lambda: layer(torch.ones(5, 4)))):
        with LogCalls() as log:
            run()
        print(f"{label}: {len(log.calls)} calls")
        print(textwrap.fill(", ".join(log.calls), 86, initial_indent="  ",
                            subsequent_indent="  "))
    aten = [n for n in torch._C._dispatch_get_all_op_names() if n.startswith("aten::")]
    print(f"ATen operators, counting each overload: {len(aten):,}")
