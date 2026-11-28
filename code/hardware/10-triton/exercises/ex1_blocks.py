"""s01's add on 1,000 floats at tiles of 64, 128, 512 and 1,024: programs launched, lanes of
the last tile masked off, and the result each time."""
import common  # noqa: F401
import torch
import triton
from s01_add import add

x, y = torch.randn(1000), torch.randn(1000)
for block in (64, 128, 256, 512, 1024):
    programs = triton.cdiv(1000, block)
    masked = programs * block - 1000
    print(f"tile {block:4d}: {programs:2d} programs, {masked:3d} masked lanes,"
          f" equal to torch: {torch.equal(add(x, y, block), x + y)}")
