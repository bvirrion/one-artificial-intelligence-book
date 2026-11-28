import torch
import triton
import triton.language as tl


@triton.jit
def attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, T, scale, D: tl.constexpr,
                BQ: tl.constexpr, BK: tl.constexpr):
    """Causal attention for one (batch x head) slice and one block of queries,
    with an online softmax over blocks of keys: running max m, running sum ssum,
    and an accumulator rescaled whenever the max grows."""
    base = tl.program_id(0) * T * D
    rq = tl.program_id(1) * BQ + tl.arange(0, BQ)
    rd, qmask = tl.arange(0, D), rq[:, None] < T
    q = tl.load(q_ptr + base + rq[:, None] * D + rd[None, :], mask=qmask, other=0.0)
    m, ssum = tl.full((BQ,), -float("inf"), tl.float32), tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, D), tl.float32)
    for k0 in range(0, (tl.program_id(1) + 1) * BQ, BK):  # later keys: masked
        rk = k0 + tl.arange(0, BK)
        kv, kmask = base + rk[:, None] * D + rd[None, :], rk[:, None] < T
        k = tl.load(k_ptr + kv, mask=kmask, other=0.0)
        v = tl.load(v_ptr + kv, mask=kmask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((rk[None, :] <= rq[:, None]) & (rk[None, :] < T), s, -float("inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)  # rescale what was summed under the old max
        ssum = ssum * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m = m_new
    out = acc / ssum[:, None]
    tl.store(o_ptr + base + rq[:, None] * D + rd[None, :], out, mask=qmask)


def attention(q, k, v, bq=16, bk=16):
    """q, k, v: contiguous (B, H, T, D), D a power of two. Causal."""
    B, H, T, D = q.shape
    o = torch.empty_like(q)
    attn_kernel[(B * H, triton.cdiv(T, bq))](q, k, v, o, T, D**-0.5, D=D, BQ=bq, BK=bk)
    return o
