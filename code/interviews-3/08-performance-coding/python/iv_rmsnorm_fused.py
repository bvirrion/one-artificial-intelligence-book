import torch
import triton
import triton.language as tl


@triton.jit
def add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, res_ptr, n, eps,
                       BLOCK: tl.constexpr):
    """Per row: s = x + r (stored as the new residual), then
    out = s / sqrt(mean(s^2) + eps) * w. One read of x, r, w; two writes."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n
    s = tl.load(x_ptr + row * n + cols, mask=mask, other=0.0)
    s += tl.load(r_ptr + row * n + cols, mask=mask, other=0.0)
    tl.store(res_ptr + row * n + cols, s, mask=mask)
    inv = 1.0 / tl.sqrt(tl.sum(s * s, axis=0) / n + eps)  # mean over n, not BLOCK
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * n + cols, s * inv * w, mask=mask)


def add_rmsnorm(x, r, w, eps=1e-6):
    """x, r: contiguous (rows, n); w: (n,). Returns (normed, new residual)."""
    out, res = torch.empty_like(x), torch.empty_like(x)
    block = triton.next_power_of_2(x.shape[1])
    add_rmsnorm_kernel[(x.shape[0],)](x, r, w, out, res, x.shape[1], eps, BLOCK=block)
    return out, res
