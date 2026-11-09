"""(B, 1) minus (B,) runs, and it trains the wrong thing. Check the identity."""
import numpy as np
import torch

rng = np.random.default_rng(0)
q = torch.as_tensor(rng.normal(3.0, 1.0, size=(8, 1)))
y = torch.as_tensor(rng.normal(5.0, 2.0, size=8))
wrong = float(((q - y) ** 2).mean())
right = float(((q[:, 0] - y) ** 2).mean())
identity = float((q.mean() - y.mean()) ** 2 + q.var(unbiased=False) + y.var(unbiased=False))
print(f"shape of the difference: {tuple((q - y).shape)}")
print(f"the slip {wrong:.4f}, the identity {identity:.4f}, the right loss {right:.4f}")
fit = torch.nn.Parameter(torch.zeros(8, 1))
opt = torch.optim.SGD([fit], lr=0.1)
for _ in range(500):
    loss = ((fit - y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"after 500 steps every output is near the mean target {float(y.mean()):.4f}:",
      " ".join(f"{float(v):.4f}" for v in fit.detach()[:3, 0]))
print("targets:", " ".join(f"{float(v):.4f}" for v in y[:3]))
