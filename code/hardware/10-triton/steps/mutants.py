"""Four plausible bugs in s01, s04 and s07, each in a kernel of its own: a missing mask, a
softmax without its max, a wrong stride, and a float16 accumulator. The add without a mask runs
on views of padded buffers, so its stray loads and stores land in memory the test owns and
can inspect: a stray store makes the result NaN."""
import torch
import triton
import triton.language as tl
from s01_add import add
from s04_softmax import softmax
from s07_matmul import matmul


@triton.jit
def add_no_mask(x_ptr, y_ptr, z_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(z_ptr + offsets, tl.load(x_ptr + offsets) + tl.load(y_ptr + offsets))


def add_unmasked(x, y, block=256):
    pad = triton.cdiv(x.numel(), block) * block
    xs, ys, zs = torch.full((pad,), -1.0), torch.full((pad,), -1.0), torch.full((pad,), 7.0)
    xs[:x.numel()], ys[:x.numel()] = x, y
    z = zs[:x.numel()]
    add_no_mask[(triton.cdiv(x.numel(), block),)](xs, ys, z, x.numel(), BLOCK=block)
    stray = (zs[x.numel():] != 7.0).any()       # a store past the end overwrote a sentinel
    return z * float("nan") if stray else z


@triton.jit
def softmax_no_max(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(in_ptr + row * stride + cols, mask=cols < n_cols, other=-float("inf"))
    num = tl.exp(x)
    tl.store(out_ptr + row * stride + cols, num / tl.sum(num, axis=0), mask=cols < n_cols)


def softmax_unshifted(x):
    out = torch.empty_like(x)
    softmax_no_max[(x.shape[0],)](out, x, x.stride(0), x.shape[1],
                                  BLOCK=triton.next_power_of_2(x.shape[1]))
    return out


@triton.jit
def matmul_kernel_bug(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, F16: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float16 if F16 else tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak,
                    mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.0)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn,
                    mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b).to(acc.dtype)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.float32),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def matmul_bug(a, b, wrong_stride=False, f16=False, bm=32, bn=32, bk=16):
    (M, K), (_, N) = a.shape, b.shape
    c = torch.empty(M, N)
    sbk, sbn = b.stride()
    if wrong_stride:
        sbk = N                                  # assumes B is contiguous; right only then
        b = b.t().contiguous().t()               # ...and here it is not
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    matmul_kernel_bug[grid](a, b, c, M, N, K, *a.stride(), sbk, sbn, *c.stride(),
                            BM=bm, BN=bn, BK=bk, F16=f16)
    return c


MUTANTS = {
    "add without a mask": (add_unmasked, softmax, matmul),
    "softmax without max": (add, softmax_unshifted, matmul),
    "matmul, wrong stride": (add, softmax, lambda a, b: matmul_bug(a, b, wrong_stride=True)),
    "matmul, float16 accum.": (add, softmax, lambda a, b: matmul_bug(a, b, f16=True)),
}
