"""s03 with a backward pass. The kernel also writes each row's logsumexp L = m + log(ell); the
backward, in torch, recomputes P = exp(S - L) from Q, K and L instead of storing it, and forms
dV, dP, dS, dQ and dK from it. Gradients checked against autograd through lab.gpt's lines."""
import torch
import triton
import triton.language as tl
from acceptance import accept, summary

torch.set_num_threads(1)


@triton.jit
def attention_kernel(q_ptr, k_ptr, v_ptr, o_ptr, l_ptr, stride_h, stride_t, T, scale,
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
    tl.store(l_ptr + head * T + rows, m + tl.log(ell), mask=rows < T)


def attention(q, k, v, out, block_m=32, block_n=32, lse=None):
    heads, T, d = q.shape
    assert q.stride() == k.stride() == v.stride() == out.stride() and q.stride(2) == 1
    grid = (heads, triton.cdiv(T, block_m))
    lse = q.new_empty(heads, T) if lse is None else lse
    attention_kernel[grid](q, k, v, out, lse, q.stride(0), q.stride(1), T, d**-0.5,
                           BLOCK_M=block_m, BLOCK_N=block_n, D=d)
    return out


class FlashAttention(torch.autograd.Function):
    """Forward by the kernel, which keeps O and L; backward in torch, P recomputed from L."""

    @staticmethod
    def forward(ctx, q, k, v):
        q, k, v = (x.detach().contiguous() for x in (q, k, v))
        o, lse = torch.empty_like(q), q.new_empty(q.shape[:2])
        attention(q, k, v, o, lse=lse)
        ctx.save_for_backward(q, k, v, o, lse)                 # no T x T tensor kept
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        T, d = q.shape[1:]
        future = torch.ones(T, T, dtype=torch.bool).triu(1)
        p = (q @ k.transpose(-2, -1) * d**-0.5 - lse[..., None]).exp().masked_fill(future, 0)
        dv = p.transpose(-2, -1) @ do
        ds = p * (do @ v.transpose(-2, -1) - (do * o).sum(-1, keepdim=True))
        return ds @ k * d**-0.5, ds.transpose(-2, -1) @ q * d**-0.5, dv


if __name__ == "__main__":
    from s01_reference import gpt_lines
    print(summary("forward, with L stored", accept(attention)))
    for T in (1, 50, 128, 130):
        g = torch.Generator().manual_seed(T)
        q, k, v, do = (torch.randn(2, T, 32, generator=g) for _ in range(4))
        mine = torch.autograd.grad(FlashAttention.apply(q.requires_grad_(), k.requires_grad_(),
                                                        v.requires_grad_()), (q, k, v), do)
        out = torch.empty_like(q)
        gpt_lines(q, k, v, out)
        theirs = torch.autograd.grad(out, (q, k, v), do)
        diffs = [(a - b).abs().max().item() for a, b in zip(mine, theirs, strict=True)]
        print(f"T {T:3d}: dQ, dK, dV differ from autograd by at most"
              f" {', '.join(f'{x:.1e}' for x in diffs)}")
