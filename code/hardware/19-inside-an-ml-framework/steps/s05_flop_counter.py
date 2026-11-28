"""A dispatch mode that counts the FLOPs of every matrix product in one training step of
the running project's SMALL model, by operator; against torch.utils.flop_counter and
against lab.accounting's count, made before running anything."""
import collections
import math

import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode


class CountFlops(TorchDispatchMode):
    """2 FLOPs per multiply-add of mm, addmm and bmm; every other operator counted as a call."""

    def __init__(self):
        super().__init__()
        self.flops, self.calls = collections.Counter(), collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        self.calls[name] += 1
        if name in ("mm", "addmm", "bmm"):
            a, b = (args[1], args[2]) if name == "addmm" else (args[0], args[1])
            self.flops[name] += 2 * math.prod(a.shape) * b.shape[-1]
        return func(*args, **(kwargs or {}))


def step(model, ids):
    logits = model(ids[:, :-1])
    F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).backward()


if __name__ == "__main__":
    torch.manual_seed(0)
    model, (B, T) = GPT(SMALL), (8, 64)
    ids = torch.randint(0, SMALL.vocab_size, (B, T + 1))
    with CountFlops() as ours:
        step(model, ids)
    with FlopCounterMode(display=False) as theirs:
        step(model, ids)
    d, ff, h, N, v = (SMALL.d, SMALL.ff_mult * SMALL.d, SMALL.heads, SMALL.layers,
                      SMALL.vocab_size)
    per_seq = (N * (8 * T * d * d + 4 * h * T * T * SMALL.head_d + 4 * T * d * ff)
               + 2 * T * d * v)
    counted = 3 * B * per_seq                     # a backward is twice a forward
    print(f"{sum(ours.calls.values())} operator calls, {len(ours.calls)} operators")
    print("matrix-product FLOPs: " + ", ".join(f"{k} {n:,}" for k, n in ours.flops.items()))
    print(f"our dispatch mode       : {sum(ours.flops.values()):,}")
    print(f"torch.utils.flop_counter: {theirs.get_total_flops():,}")
    print(f"lab.accounting, 3 x fwd : {counted:,}")
