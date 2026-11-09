"""Equal areas: constant 0.05 and cosine from 0.1 both sum to 78.5 over 10 epochs. Five seeds each."""
import math

import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
SCHEDULES = {
    "constant 0.05": lambda step: 0.05,
    "cosine from 0.1": lambda step: 0.05 * (1 + math.cos(math.pi * step / 1570)),
}
for name, lr_at in SCHEDULES.items():
    scores, losses = [], []
    for seed in range(5):
        torch.manual_seed(seed)
        model = mlp((784, 128, 10))
        opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
        step = 0
        for _ in range(10):
            for batch in torch.randperm(10000).split(64):
                for group in opt.param_groups:
                    group["lr"] = lr_at(step)
                loss = F.cross_entropy(model(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
            losses.append(F.cross_entropy(model(x), y).item())
    area = sum(lr_at(step) for step in range(1570))
    s, t = torch.tensor(scores), torch.tensor(losses)
    print(f"{name:16s} area {area:5.1f}  training loss {t.mean():.3f} +- {t.std():.3f}"
          f"  test {s.mean():.4f} +- {s.std():.4f}")
