"""A first Triton kernel: z = x + y over 1,000 floats, one program per tile of 256. Every Triton
listing in this book runs under Triton's interpreter (TRITON_INTERPRET=1, set by the book's
tools), on the CPU, with numpy: it shows what a kernel computes, never how fast."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)                     # which program am I?
    offsets = pid * BLOCK + tl.arange(0, BLOCK)  # the tile of indices this program owns
    mask = offsets < n                         # which of them exist
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(z_ptr + offsets, x + y, mask=mask)


def add(x, y, block=256):
    z = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), block),)    # programs, not threads
    add_kernel[grid](x, y, z, x.numel(), BLOCK=block)
    return z


if __name__ == "__main__":
    print("TRITON_INTERPRET =", os.environ.get("TRITON_INTERPRET"))
    x = torch.randn(1000, generator=torch.Generator().manual_seed(0))
    y = torch.randn(1000, generator=torch.Generator().manual_seed(1))
    z = add(x, y)
    print(f"programs: {triton.cdiv(1000, 256)}, equal to torch: {torch.equal(z, x + y)}")
