import torch
from toy import Toy, features

model = Toy(instances=1, n=20, m=5)
print("W", tuple(model.W.shape), " b", tuple(model.b.shape),
      f" {sum(p.numel() for p in model.parameters())} parameters")
x = features(1, 20, 4, 0.9, torch.Generator().manual_seed(0))
with torch.no_grad():
    h = torch.einsum("imn,ibn->ibm", model.W, x)
    out = model(x)
print("input x:", tuple(x.shape), " squeezed h:", tuple(h.shape),
      " output x':", tuple(out.shape))
importance = 0.9 ** torch.arange(20.0)
loss = (importance * (x - out) ** 2).mean(1).sum(1)
print(f"untrained loss on 4 samples: {loss.item():.4f}")
