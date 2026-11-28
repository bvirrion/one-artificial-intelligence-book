"""s02 made causal: a query sees only keys at or before it. The loop stops after the key tile
that holds the tile's last query, so the tiles above the diagonal are skipped, never loaded;
the scores of the tiles it visits are masked. Checked by the causal acceptance test."""
import torch
import triton
import triton.language as tl
from acceptance import accept, summary

torch.set_num_threads(1)


@triton.jit
def attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, stride_h, stride_t, T, scale,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, D)
    base = head * stride_h
    inside = rows[:, None] < T
    q = tl.load(q_ptr + base + rows[:, None] * stride_t + dims[None, :], mask=inside, other=0.0)
    m = tl.full((BLOCK_M,), float("-inf"), tl.float32)        # running max of each row
    ell = tl.zeros((BLOCK_M,), tl.float32)                     # running sum of exponentials
    acc = tl.zeros((BLOCK_M, D), tl.float32)                   # O, not yet divided by ell
    hi = tl.minimum((tile + 1) * BLOCK_M, T)                   # keys after this are skipped
    for start in range(0, hi, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        kv = base + cols[:, None] * stride_t + dims[None, :]
        k = tl.load(k_ptr + kv, mask=cols[:, None] < T, other=0.0)
        v = tl.load(v_ptr + kv, mask=cols[:, None] < T, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(cols[None, :] <= rows[:, None], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)                              # rescales what came before
        ell = alpha * ell + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m = m_new
    out = acc / ell[:, None]
    tl.store(o_ptr + base + rows[:, None] * stride_t + dims[None, :], out, mask=inside)


def attention(q, k, v, out, block_m=32, block_n=32):
    heads, T, d = q.shape
    assert q.stride() == k.stride() == v.stride() == out.stride() and q.stride(2) == 1
    grid = (heads, triton.cdiv(T, block_m))
    attention_kernel[grid](q, k, v, out, q.stride(0), q.stride(1), T, d**-0.5,
                           BLOCK_M=block_m, BLOCK_N=block_n, D=d)
    return out


if __name__ == "__main__":
    print(summary("causal kernel", accept(attention)))
    for bm, bn in ((16, 16), (64, 32), (32, 64), (128, 64)):
        result = accept(lambda q, k, v, o, bm=bm, bn=bn: attention(q, k, v, o, bm, bn))
        print(summary(f"tiles {bm} x {bn}", result))
