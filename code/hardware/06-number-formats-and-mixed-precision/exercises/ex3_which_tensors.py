"""Which of SMALL's tensors lose their gradient in s06's float16 backward at k = 256, measured on
the warmed model of s05; then s06's two runs again at k = 1, a whole step in one backward."""
import copy

import common  # noqa: F401
import torch.nn.functional as F
from precision_runs import run, warm

model, _, (x, y) = warm(50)
half = copy.deepcopy(model).half()
F.cross_entropy(half(x).float().flatten(0, 1), y.flatten()).div(256).backward()
F.cross_entropy(model(x).flatten(0, 1), y.flatten()).div(256).backward()
lost, zeros, moving_total = [], 0, 0
for (name, h), p in zip(half.named_parameters(), model.parameters(), strict=True):
    moving = p.grad != 0
    zero = ((h.grad == 0) & moving).sum().item()
    lost.append((zero / moving.sum().item(), name))
    zeros, moving_total = zeros + zero, moving_total + moving.sum().item()
print("largest shares of nonzero float32 gradient entries that are zero in float16, k = 256:")
for share, name in sorted(lost, reverse=True)[:4]:
    print(f"  {name:32s} {share:6.1%}")
print(f"  all {moving_total:,} nonzero entries: {zeros / moving_total:.1%}")
plain, _ = run("float32", k=1)
fp16, skipped = run("float16", k=1)
for (step, a), (_, b) in zip(plain, fp16, strict=True):
    if step % 100 == 0:
        print(f"k = 1, step {step:3d}: float32 {a:.3f}, float16 unscaled {b:.3f}")
print(f"k = 1, skipped {skipped}")
