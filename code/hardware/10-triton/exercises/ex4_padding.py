"""s07's matmul on 96 x 80 x 72 at four tile shapes: multiply-adds the tiles do, against the
96 x 80 x 72 the product needs; the rest is padding the masks fill with zeros. Counted."""
import common  # noqa: F401
import torch
import triton
from s07_matmul import matmul

M, N, K = 96, 80, 72
a, b = torch.randn(M, K), torch.randn(K, N)
for bm, bn, bk in ((16, 16, 16), (32, 32, 16), (64, 64, 32), (128, 128, 64)):
    done = (triton.cdiv(M, bm) * bm) * (triton.cdiv(N, bn) * bn) * (triton.cdiv(K, bk) * bk)
    ok = torch.allclose(matmul(a, b, bm, bn, bk), a @ b, atol=1e-4)
    print(f"{bm:3d}x{bn:3d}x{bk:2d}: {done:8d} multiply-adds for {M * N * K}, padding"
          f" {1 - M * N * K / done:5.1%}, correct: {ok}")
