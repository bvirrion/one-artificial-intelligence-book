"""Exercise 4: 30% global magnitude pruning, then 8-bit symmetric quantisation per row; loss and bytes."""
from pathlib import Path

from lab.quant import matrices, quantised_copy, size_bytes

source = (Path(__file__).resolve().parents[1] / "steps" / "s02_prune_once.py").read_text(encoding="utf8")
exec(source[: source.index('print("sparsity')])  # model, val, prune, zeros, full_loss
base = full_loss(model, val)  # noqa: F821
pruned, masks = prune(model, 0.3)  # noqa: F821
both = quantised_copy(pruned, 8, axis=0)
print(f"pruned 30%: {full_loss(pruned, val) - base:+.4f}; 8 bits per row alone: "  # noqa: F821
      f"{full_loss(quantised_copy(model, 8, axis=0), val) - base:+.4f}; both: {full_loss(both, val) - base:+.4f}")  # noqa: F821
print(f"zeros after quantising: {zeros(both):.1%}")  # noqa: F821
others = sum(4 * p.numel() for p in model.parameters() if p.dim() < 2)  # noqa: F821
csr = sum(3 * int((p != 0).sum()) + 4 * (p.shape[0] + 1) + 4 * p.shape[0] for _, p in matrices(both)) + others
print(f"bytes: 8-bit dense per row {size_bytes(model, 8, axis=0):,}; "  # noqa: F821
      f"CSR with 8-bit values, 16-bit columns, 32-bit row starts and per-row scales {csr:,}")
