"""Exercise 8: sharpness every 5 steps for 60 steps at four rates, as a share of the limit 2 (1 + momentum) / rate."""
import ast
from pathlib import Path

import torch
import torch.nn.functional as F

step = Path(__file__).resolve().parents[1] / "steps" / "s10_curvature.py"
tree = ast.parse(step.read_text(encoding="utf8"))
tree.body = tree.body[: max(i for i, n in enumerate(tree.body) if isinstance(n, ast.FunctionDef)) + 1]
s = {"__name__": "s10"}
exec(compile(tree, str(step), "exec"), s)
CHECKS = range(5, 61, 5)
print("rate   rate x sharpness / (2 (1 + momentum)) after steps " + ", ".join(str(c) for c in CHECKS))
for rate in (0.5, 1.0, 2.0, 2.83):
    torch.manual_seed(0)
    model = s["TinyGPT"](s["tok"].vocab_size, d=s["WIDTH"], block_size=s["BLOCK"])
    opt = torch.optim.SGD(model.parameters(), lr=rate, momentum=s["MOMENTUM"])
    g = torch.Generator().manual_seed(100)
    shares = []
    for k in range(1, max(CHECKS) + 1):
        x, y = s["global_batch"](s["train_data"], g, 1, s["BATCH"], s["BLOCK"], 0)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if k in CHECKS:
            shares.append(rate / s["limit"](s["sharpness"](model)))
    print(f"{rate:4.2f}   " + " ".join(f"{v:4.2f}" for v in shares))
