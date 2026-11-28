"""A softmax for rows longer than one tile: the program walks the row in tiles of 256, keeping a
running max m and a running sum s, rescaling s by exp(m_old - m_new) when the max grows, then
a second pass writes exp(x - m) / s. Checked against torch on rows of 3,000 with large logits."""
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_online(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    m = -float("inf")
    s = 0.0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(in_ptr + row * stride + cols, mask=cols < n_cols, other=-float("inf"))
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(in_ptr + row * stride + cols, mask=cols < n_cols, other=-float("inf"))
        tl.store(out_ptr + row * stride + cols, tl.exp(x - m) / s, mask=cols < n_cols)


x = torch.randn(5, 3000, generator=torch.Generator().manual_seed(0)) * 30
out = torch.empty_like(x)
softmax_online[(5,)](out, x, x.stride(0), 3000, BLOCK=256)
print(f"tiles per row: {triton.cdiv(3000, 256)}; max |difference| from torch"
      f" {(out - torch.softmax(x, 1)).abs().max().item():.1e}; nan: {out.isnan().any().item()}")
