"""The global traffic of s03's kernel, counted. Under the interpreter every tl.load and tl.store
goes through two methods of Triton's InterpreterBuilder; wrapped, they count the bytes each
call moves (masked-off lanes move nothing) and the distinct addresses it reads. Against a model
of the kernel: Q read and O written once, K and V read once for each tile of queries."""
from math import ceil

import numpy as np
import torch
from s03_causal import attention
from triton.runtime.interpreter import InterpreterBuilder

torch.set_num_threads(1)
COUNT = {"read": 0, "written": 0, "addresses": set()}
LOAD, STORE = InterpreterBuilder.create_masked_load, InterpreterBuilder.create_masked_store


def counted_load(self, ptrs, mask, *rest):
    hit = np.broadcast_to(mask.data, ptrs.data.shape)
    COUNT["read"] += int(hit.sum()) * ptrs.get_element_ty().primitive_bitwidth // 8
    COUNT["addresses"].update(ptrs.data[hit].tolist())
    return LOAD(self, ptrs, mask, *rest)


def counted_store(self, ptrs, value, mask, *rest):
    hit = np.broadcast_to(mask.data, ptrs.data.shape)
    COUNT["written"] += int(hit.sum()) * ptrs.get_element_ty().primitive_bitwidth // 8
    return STORE(self, ptrs, value, mask, *rest)


def kernel_bytes(T, d, block_m=32, block_n=32, heads=1, size=4):
    """The model: for each tile of queries, every key up to the tile's last query, rounded up
    to whole key tiles but not past T, is read from K and from V."""
    keys = sum(min(ceil(min((t + 1) * block_m, T) / block_n) * block_n, T)
               for t in range(ceil(T / block_m)))
    return heads * size * d * (2 * T + 2 * keys)


if __name__ == "__main__":
    InterpreterBuilder.create_masked_load = counted_load
    InterpreterBuilder.create_masked_store = counted_store
    d = 32
    for T in (16, 50, 64, 100, 128, 256):
        COUNT.update(read=0, written=0, addresses=set())
        q, k, v = torch.randn(3, 1, T, d).unbind(0)
        attention(q, k, v, torch.empty_like(q))
        counted, distinct = COUNT["read"] + COUNT["written"], 4 * len(COUNT["addresses"])
        print(f"T {T:3d}: counted {counted:7,d} bytes, model {kernel_bytes(T, d):7,d},"
              f" equal {counted == kernel_bytes(T, d)}; {distinct:6,d} distinct,"
              f" each read {COUNT['read'] / distinct:.2f} times")
