import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # one program per row; the whole row in one block
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)  # padding is -inf: it never wins the max
    e = tl.exp(x)  # and exp(-inf) = 0 adds nothing to the sum
    tl.store(out_ptr + row * stride + cols, e / tl.sum(e, axis=0), mask=mask)


def softmax(x):
    """Row softmax of a contiguous 2-D tensor, fused: one read, one write."""
    out = torch.empty_like(x)
    block = triton.next_power_of_2(x.shape[1])
    softmax_kernel[(x.shape[0],)](x, out, x.shape[1], x.stride(0), BLOCK=block)
    return out
