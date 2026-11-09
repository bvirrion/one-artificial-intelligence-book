"""Exercise 7: the simple noise scale B = tr(Sigma) / |G|^2 from 256 one-window gradients, at three points of a run."""
import ast
from pathlib import Path

import torch
import torch.nn.functional as F

step = Path(__file__).resolve().parents[1] / "steps" / "s02_budget.py"
tree = ast.parse(step.read_text(encoding="utf8"))
tree.body = tree.body[: max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)) + 1]
s = {"__name__": "s02"}
exec(compile(tree, str(step), "exec"), s)
N = 256
xs, ys = s["global_batch"](s["train_data"], torch.Generator().manual_seed(11), 1, N, s["BLOCK"], 0)


def noise_scale(model):
    """tr(Sigma) and |G|^2, each estimated without bias from N per-window gradients."""
    grads = []
    for i in range(N):
        loss = F.cross_entropy(model(xs[i : i + 1]).flatten(0, 1), ys[i].flatten())
        grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(model.parameters()))]))
    grads = torch.stack(grads).double()
    mean = grads.mean(0)
    trace = ((grads - mean) ** 2).sum(1).sum().item() / (N - 1)
    g2 = (mean @ mean).item() - trace / N
    return trace, g2


torch.manual_seed(0)
model = s["TinyGPT"](s["tok"].vocab_size, d=s["WIDTH"], block_size=s["BLOCK"])
opt = torch.optim.SGD(model.parameters(), lr=1.0, momentum=s["MOMENTUM"])
g = torch.Generator().manual_seed(100)
done = 0
for target in (0, 30, 100):
    while done < target:
        x, y = s["global_batch"](s["train_data"], g, 1, 128, s["BLOCK"], 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        done += 1
    trace, g2 = noise_scale(model)
    print(f"after {done:3d} steps at batch 128, rate 1: tr(Sigma) {trace:8.4f}, |G|^2 {g2:7.4f}, "
          f"noise scale {trace / g2:6.1f} windows")
