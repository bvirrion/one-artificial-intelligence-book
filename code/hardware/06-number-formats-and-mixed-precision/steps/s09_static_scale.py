"""A loss scale S: the gradients of s05's step at k = 256, multiplied by S and kept in float16,
and the share lost to zero or to overflow; then 300 steps with S = 4,096."""
import torch
import torch.nn.functional as F
from precision_runs import run, warm

model, _, (x, y) = warm(50)
logits = model(x)
logits.retain_grad()
F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
g = torch.cat([logits.grad.flatten(), *(p.grad.flatten() for p in model.parameters())])
g = g[g != 0].abs() / 256
for S in (1, 2**4, 2**8, 2**12, 2**16, 2**20, 2**24):
    h = (g * S).half()
    print(f"S = 2^{S.bit_length() - 1:<2d}  to zero {(h == 0).float().mean():6.1%}  "
          f"overflow {torch.isinf(h).float().mean():6.1%}  largest {g.max() * S:9.3g}")
plain, _ = run("float32", k=256)
scaled, skipped = run("float16", k=256, scale=2.0**12)
print(f"{'step':>5s} {'float32':>8s} {'float16, S = 4096':>18s}")
for (step, a), (_, b) in zip(plain, scaled, strict=True):
    print(f"{step:5d} {a:8.3f} {b:18.3f}")
print(f"updates skipped for inf or NaN: {skipped}")
