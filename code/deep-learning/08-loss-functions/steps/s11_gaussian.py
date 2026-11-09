import math

import torch
from lab.nets import mlp

rng = torch.Generator().manual_seed(0)
x = torch.rand(2000, 1, generator=rng) * 2 - 1
truth = 0.1 + 0.6 * x.abs()
y = torch.sin(3 * x) + truth * torch.randn(2000, 1, generator=rng)


def nll(mean, log_var, y):
    return 0.5 * (log_var + (y - mean) ** 2 / log_var.exp()).mean()


torch.manual_seed(0)
model = mlp((1, 64, 64, 2))
opt = torch.optim.Adam(model.parameters(), lr=0.005)
for _ in range(3000):
    out = model(x)
    loss = nll(out[:, :1], out[:, 1:], y)
    opt.zero_grad()
    loss.backward()
    opt.step()

probe = torch.tensor([[-1.0], [-0.5], [0.0], [0.5], [1.0]])
with torch.no_grad():
    out = model(probe)
for p, s in zip(probe.flatten().tolist(), out[:, 1].mul(0.5).exp().tolist(), strict=True):
    print(f"x = {p:5.2f}  learned sigma {s:.3f}  true sigma {0.1 + 0.6 * abs(p):.3f}")

mean = torch.tensor([[0.3]], requires_grad=True)
g_nll = torch.autograd.grad(nll(mean, torch.zeros(1, 1), torch.tensor([[1.0]])), mean)[0].item()
mean = torch.tensor([[0.3]], requires_grad=True)
g_se = torch.autograd.grad(0.5 * ((mean - 1.0) ** 2).mean(), mean)[0].item()
print(f"with the variance held at 1: gradient {g_nll:.4f} against half squared error's {g_se:.4f}"
      f"; the loss differs only by ln(2 pi)/2 = {math.log(2 * math.pi) / 2:.3f} if you keep the constant")
