"""Stochastic rounding from float32 to bfloat16: add 16 random low bits, then truncate. s04's sum
of 10,000 ones, and s07's AdamW updates at the smallest learning rate, rounded both ways."""
import common  # noqa: F401
import torch
from precision_runs import warm

g = torch.Generator().manual_seed(0)


def stochastic(x):
    bits = x.float().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, generator=g, dtype=torch.int32)
    return ((bits + noise) & ~0xFFFF).view(torch.float32).bfloat16()  # exact: low bits zero


for name, rounder in (("nearest", lambda x: x.bfloat16()), ("stochastic", stochastic)):
    totals = []
    for _ in range(8):  # eight runs: stochastic rounding is right on average, not every time
        total = torch.zeros((), dtype=torch.bfloat16)
        for _ in range(10_000):
            total = rounder(total.float() + 1)
        totals.append(total.item())
    print(f"{name:10s}: 10,000 ones sum to {min(totals):g} to {max(totals):g}, "
          f"mean {sum(totals) / 8:g}")

model, opt, _ = warm(50)
lr = 2e-5
for name, rounder in (("nearest", lambda x: x.bfloat16()), ("stochastic", stochastic)):
    moved, wanted = 0.0, 0.0
    for p in model.parameters():
        s = opt.state[p]
        update = lr * s["exp_avg"] / (s["exp_avg_sq"].sqrt() + 1e-8)
        w = p.detach().bfloat16()
        moved += (w.float() - rounder(w.float() - update).float()).abs().sum().item()
        wanted += update.abs().sum().item()
    print(f"{name:10s}: at lr {lr:g}, the bfloat16 weights move {moved / wanted:.3f} of the "
          f"update's total size")
