"""The bytes of lab.gpt's attention lines, counted the same way for every T: a TorchDispatchMode
sees each aten operation, and an operation whose output is new memory (not a view) reads all
its inputs and writes all its outputs once. Against s06's model of the kernel, 32 x 32 tiles,
for BASE's 4 heads of 32. A count of what eager PyTorch asks memory for, never timed."""
import torch
from s06_count import kernel_bytes
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

torch.set_num_threads(1)
FUTURE = torch.ones(2048, 2048, dtype=torch.bool).triu(1)


class Traffic(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.bytes, self.ops = 0, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        ins = [x for x in tree_leaves((args, kwargs)) if isinstance(x, torch.Tensor)]
        outs = [x for x in tree_leaves(out) if isinstance(x, torch.Tensor)]
        old = {x.untyped_storage().data_ptr() for x in ins}
        if any(x.untyped_storage().data_ptr() not in old for x in outs):     # not a view
            self.bytes += sum(x.numel() * x.element_size() for x in ins + outs)
            self.ops.append(func.__name__)
        return out


def gpt_lines(q, k, v):                         # lab.gpt.CausalSelfAttention.forward
    T, d = q.shape[1:]
    scores = q @ k.transpose(-2, -1) / d**0.5
    scores = scores.masked_fill(FUTURE[:T, :T], float("-inf"))
    return scores.softmax(dim=-1) @ v


if __name__ == "__main__":
    heads, d = 4, 32
    for T in (128, 256, 512, 1024, 2048):
        q, k, v = torch.randn(3, heads, T, d).unbind(0)
        with Traffic() as count:
            gpt_lines(q, k, v)
        if T == 128:
            print("operations:", ", ".join(count.ops))
        flash = kernel_bytes(T, d, heads=heads)
        print(f"T {T:4d}: lab.gpt {count.bytes / 2**20:7.1f} MiB,"
              f" kernel {flash / 2**20:5.2f} MiB, ratio {count.bytes / flash:5.1f}")
