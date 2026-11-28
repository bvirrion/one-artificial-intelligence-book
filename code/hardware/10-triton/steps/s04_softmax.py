"""A fused softmax: one program per row, the whole row in one tile. The row has 1,000 columns;
tiles must be a power of two, so the tile is 1,024 and the mask pads with -inf, which exp turns
into 0. Checked against torch.softmax on a 37 x 1000 input."""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                  # the largest logit becomes 0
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
    x = torch.randn(37, 1000, generator=torch.Generator().manual_seed(0)) * 4
    y = softmax(x)
    diff = (y - torch.softmax(x, dim=1)).abs().max().item()
    print(f"tile {triton.next_power_of_2(1000)} for 1000 columns; max |difference| {diff:.1e}")
    print("rows sum to 1:", torch.allclose(y.sum(1), torch.ones(37)))
