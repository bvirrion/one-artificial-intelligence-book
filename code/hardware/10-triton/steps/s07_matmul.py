"""A tiled matrix product C = A B: each program owns one BM x BN tile of C, walks the K
dimension in steps of BK, multiplies a BM x BK tile of A by a BK x BN tile of B with tl.dot,
and accumulates in float32. Masks cover the edges; checked against torch on 96 x 80 x 72."""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak,
                    mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.0)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn,
                    mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul(a, b, bm=32, bn=32, bk=16):
    (M, K), (_, N) = a.shape, b.shape
    c = torch.empty(M, N)
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    matmul_kernel[grid](a, b, c, M, N, K, *a.stride(), *b.stride(), *c.stride(),
                        BM=bm, BN=bn, BK=bk)
    return c


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(96, 72, generator=g), torch.randn(72, 80, generator=g)
    c = matmul(a, b)
    diff = (c - a @ b).abs().max().item()
    print(f"grid {triton.cdiv(96, 32)} x {triton.cdiv(80, 32)} programs, K in"
          f" {triton.cdiv(72, 16)} steps; max |difference| from torch {diff:.1e}")
