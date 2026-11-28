"""s01's kernel without its mask, on 1,000 floats at the start of larger buffers, as a
tensor often sits inside another's memory. The last tile reaches 24 elements past the
end: nothing reports it, and sentinels after the end show what it read and wrote."""
import torch
import triton
import triton.language as tl


@triton.jit
def add_no_mask(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(z_ptr + offsets, tl.load(x_ptr + offsets) + tl.load(y_ptr + offsets))


n, block = 1000, 256
x_mem = torch.full((1024,), -1.0)       # 1,000 elements, then 24 that belong to others
y_mem = torch.full((1024,), -1.0)
z_mem = torch.full((1024,), 7.0)
x, y, z = x_mem[:n], y_mem[:n], z_mem[:n]
x.copy_(torch.arange(n, dtype=torch.float32))
y.fill_(1.0)
add_no_mask[(triton.cdiv(n, block),)](x, y, z, n, BLOCK=block)
print("first 1,000 right:", torch.equal(z, x + 1))
print("the 24 after the end, which held 7.0, now hold:", z_mem[n:].unique().tolist())
