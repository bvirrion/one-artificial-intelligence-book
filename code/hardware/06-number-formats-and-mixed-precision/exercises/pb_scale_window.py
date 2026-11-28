"""The weekend problem: from SMALL's gradients after 50 float32 steps, the powers of two S that
keep at least 99 % of the nonzero entries nonzero (and, stricter, normal) in float16 with none
overflowing, for one backward of k micro-batches; and what bfloat16 keeps with no scale."""
import common  # noqa: F401
import torch
import torch.nn.functional as F
from precision_runs import warm

model, _, (x, y) = warm(50)
logits = model(x)
logits.retain_grad()
F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
g = torch.cat([logits.grad.flatten(), *(p.grad.flatten() for p in model.parameters())])
g = g[g != 0].abs()
print(f"{g.numel():,} nonzero entries; smallest {g.min():.3g}, largest {g.max():.3g}")
for k in (1, 256, 4096):
    window = {"nonzero": [], "normal": []}
    for j in range(0, 64):
        h = (g / k * 2.0**j).half()
        if torch.isinf(h).any():
            break  # one inf and the step is skipped: no larger scale is usable
        if (h != 0).float().mean() >= 0.99:
            window["nonzero"].append(j)
        if (h >= 2**-14).float().mean() >= 0.99:
            window["normal"].append(j)
    spans = {name: (f"2^{js[0]} to 2^{js[-1]}" if js else "empty") for name, js in window.items()}
    bf16_zero = ((g / k).bfloat16() == 0).float().mean()
    print(f"k = {k:4d}: 99% nonzero for S = {spans['nonzero']}, 99% normal for S = "
          f"{spans['normal']}; bfloat16 at S = 1 loses {bf16_zero:.2%}")
