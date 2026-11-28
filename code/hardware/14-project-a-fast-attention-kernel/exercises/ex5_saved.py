"""What each attention keeps for its backward pass: the bytes of the tensors autograd saves,
seen through torch.autograd.graph.saved_tensors_hooks, for lab.gpt's lines and for s09's
FlashAttention, 4 heads of 32, at T from 128 to 1,024. Counted, never timed."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s07_default_traffic import gpt_lines  # noqa: E402
from s09_backward import FlashAttention  # noqa: E402

torch.set_num_threads(1)


def saved_bytes(fn, q, k, v):
    seen = {}

    def pack(x):
        seen[x.data_ptr(), x.shape] = x.numel() * x.element_size()    # each tensor once
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        fn(q, k, v)
    inputs = {x.data_ptr() for x in (q, k, v)}
    return sum(n for (ptr, _), n in seen.items() if ptr not in inputs)  # beyond Q, K, V


for T in (128, 256, 512, 1024):
    q, k, v = (x.requires_grad_() for x in torch.randn(3, 4, T, 32).unbind(0))
    mine = saved_bytes(lambda a, b, c, T=T: FlashAttention.apply(
        *(x.reshape(4, T, 32) for x in (a, b, c))), q, k, v)
    theirs = saved_bytes(gpt_lines, q, k, v)
    print(f"T {T:4d}: lab.gpt keeps {theirs / 2**20:7.2f} MiB, the kernel {mine / 2**20:5.3f} MiB"
          f" besides Q, K and V; ratio {theirs / mine:6.1f}")
