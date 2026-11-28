"""s04 without the shift by the row's maximum, on rows whose largest logit is 10 to 100:
exp(100) is above float32's largest finite value, 3.4e38."""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * stride + cols, y, mask=mask)


def softmax(x):
    rows, cols = x.shape
    out = torch.empty_like(x)
    block = triton.next_power_of_2(cols)
    softmax_kernel[(rows,)](out, x, x.stride(0), cols, BLOCK=block)
    return out


if __name__ == "__main__":
    x = torch.randn(4, 1000, generator=torch.Generator().manual_seed(0))
    x[:, 0] = torch.tensor([10.0, 80.0, 89.0, 100.0])
    y = softmax(x)
    for r in range(4):
        nan, zero = y[r].isnan().sum().item(), (y[r] == 0).sum().item()
        diff = (y[r] - torch.softmax(x[r], 0)).abs().max().item()
        print(f"largest logit {x[r].max().item():5.1f}: {nan} nan, {zero:3d} zeros,"
              f" max |difference| {diff:.1e}")
