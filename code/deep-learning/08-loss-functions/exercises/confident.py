"""The confident model: gradients at each wrong p, then the steps one logit takes to recover."""
import math

import torch
from torch.nn import functional as F


def gradient(value, name):
    z = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    logits = torch.stack([z, torch.tensor(0.0, dtype=torch.float64)]).unsqueeze(0)
    if name == "ce":
        loss = F.cross_entropy(logits, torch.tensor([0]))
    else:
        loss = F.mse_loss(F.softmax(logits, dim=1), torch.tensor([[1.0, 0.0]], dtype=torch.float64))
    return torch.autograd.grad(loss, z)[0].item()


def recovery(start, name, lr=1.0, limit=2_000_000):
    z = start
    for step in range(limit):
        if z >= 0:
            return step
        z -= lr * gradient(z, name)
    return limit


print("   start z   p correct     CE grad     SE grad   saturation ratio   steps: CE     SE")
for start in (-1.0, -2.0, -4.0, -6.0, -8.0, -10.0):
    p = math.exp(start) / (math.exp(start) + 1)
    a, b = gradient(start, "ce"), gradient(start, "se")
    print(f"{start:10.1f}  {p:10.6f}  {a:10.6f}  {b:10.7f}  {b / a:17.6f}  "
          f"{recovery(start, 'ce'):10d} {recovery(start, 'se'):6d}")
