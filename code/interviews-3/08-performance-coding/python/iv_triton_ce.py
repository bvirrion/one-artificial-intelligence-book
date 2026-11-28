import torch
import triton
import triton.language as tl


@triton.jit
def ce_kernel(z_ptr, t_ptr, loss_ptr, V, BV: tl.constexpr):
    """Cross-entropy of one row of logits against its target, reading the row
    in chunks of BV with an online log-sum-exp: m is the running max and s
    the sum of exp(z - m), rescaled when m grows. The row is never held whole."""
    row = tl.program_id(0)
    m = -float("inf")
    s = 0.0
    for v0 in range(0, V, BV):
        cols = v0 + tl.arange(0, BV)
        z = tl.load(z_ptr + row * V + cols, mask=cols < V, other=-float("inf"))
        m_new = tl.maximum(m, tl.max(z, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
        m = m_new
    target = tl.load(z_ptr + row * V + tl.load(t_ptr + row))
    tl.store(loss_ptr + row, m + tl.log(s) - target)


def cross_entropy(logits, targets, bv=64):
    """Per-row loss for contiguous (N, V) logits and (N,) integer targets."""
    loss = torch.empty(logits.shape[0])
    ce_kernel[(logits.shape[0],)](logits, targets, loss, logits.shape[1], BV=bv)
    return loss
