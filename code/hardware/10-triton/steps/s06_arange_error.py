"""s04's tile written as the row's length, 1,000, instead of the next power of two."""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(out_ptr, in_ptr, stride, n_cols):
    row = tl.program_id(0)
    cols = tl.arange(0, 1000)
    x = tl.load(in_ptr + row * stride + cols)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    tl.store(out_ptr + row * stride + cols, num / tl.sum(num, axis=0))


x = torch.randn(37, 1000)
try:
    softmax_kernel[(37,)](torch.empty_like(x), x, x.stride(0), 1000)
except triton.TritonError as error:
    print(type(error).__name__ + ":", error)
