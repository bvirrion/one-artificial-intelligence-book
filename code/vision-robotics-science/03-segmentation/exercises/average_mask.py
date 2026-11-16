"""Exercise 7: one output, two right answers. A pixel belongs to the target with probability q (the
neighbour pixels of an ambiguous prompt, q = 1/2). The binary cross-entropy of one output is least
at p = q; with two outputs and the best-of-two loss, one output can say 0 and the other 1."""
import numpy as np
import torch
import torch.nn.functional as F

for q in (0.5, 0.3):
    z = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([z], lr=1.0)
    for _ in range(500):
        loss = q * F.softplus(-z) + (1 - q) * F.softplus(z)      # BCE with target 1 w.p. q
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"q = {q}: one output learns p = {torch.sigmoid(z).item():.4f}; expected loss"
          f" {loss.item():.4f} = entropy {-(q * np.log(q) + (1 - q) * np.log(1 - q)):.4f}")
# Two outputs, best-of-two: each draw of the target trains only the output that is closer.
torch.manual_seed(0)
z = torch.tensor([-0.1, 0.1], requires_grad=True)
opt = torch.optim.SGD([z], lr=0.5)
for _ in range(2000):
    t = (torch.rand(1) < 0.5).float()
    losses = F.binary_cross_entropy_with_logits(z, t.expand(2), reduction="none")
    opt.zero_grad()
    losses.min().backward()
    opt.step()
p = torch.sigmoid(z).detach()
print(f"two outputs, best-of-two loss: p = {p[0]:.4f} and {p[1]:.4f}")
