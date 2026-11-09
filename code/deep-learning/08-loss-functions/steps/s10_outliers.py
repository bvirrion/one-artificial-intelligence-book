import torch
from torch.nn import functional as F

rng = torch.Generator().manual_seed(0)
x = torch.linspace(0, 1, 100).unsqueeze(1)
y = 2 * x + 1 + 0.05 * torch.randn(100, 1, generator=rng)
y[torch.randperm(100, generator=rng)[:10]] += 8.0
LOSSES = {"squared": F.mse_loss, "absolute": F.l1_loss, "Huber": lambda a, b: F.huber_loss(a, b, delta=0.5)}
print("the line that made the data: slope 2, intercept 1; 10 of 100 points moved up by 8")
for name, loss_fn in LOSSES.items():
    w, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=0.05)
    for _ in range(20000):
        loss = loss_fn(x * w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"{name:9s} slope {w.item():6.3f}  intercept {b.item():6.3f}")
