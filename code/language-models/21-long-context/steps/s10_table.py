import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import LONG, long, recall_by_back  # noqa: E402
from longctx import DESIGNS, build  # noqa: E402

T = LONG["T"]


def one_step(model, opt, x):
    """Laptop seconds of one training step."""
    start = time.perf_counter()
    loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
    opt.zero_grad()
    loss.backward()
    opt.step()
    return time.perf_counter() - start


torch.manual_seed(0)
x = torch.randint(528, (4, T + 1))
models = {d: build(d, T) for d in DESIGNS}
opts = {d: torch.optim.AdamW(m.parameters()) for d, m in models.items()}
times = {d: [] for d in DESIGNS}
for _ in range(8):  # in turn, so that the laptop's other jobs slow every design alike
    for d in DESIGNS:
        times[d].append(one_step(models[d], opts[d], x))
print(f"T = {T}, 4 windows a step   laptop ms   recall 0-63   128-511   prose past 64")
for design in DESIGNS:
    r = long(design)
    near = recall_by_back(r)[0]
    far = [h for h, k in zip(r["hits"], r["back"], strict=True) if k >= 128]
    prose = sum(r["prose"][64:]) / len(r["prose"][64:])
    ms = 1000 * min(times[design][1:])  # the fastest of seven, after a warm-up
    print(f"  {design:24s} {ms:9.1f}   {near:11.3f}   {sum(far) / len(far):7.3f}"
          f"   {prose:13.4f}")
