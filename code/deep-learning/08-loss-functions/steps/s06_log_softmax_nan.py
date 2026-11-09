import torch
from torch.nn import functional as F

z = torch.tensor([[1000.0, 0.0]], requires_grad=True)
p = torch.softmax(z, dim=1)
print("softmax:", p.tolist())
print("log of it:", torch.log(p).tolist())
loss = -torch.log(p)[0, 1]
print("loss for the class it says is impossible:", loss.item())
loss.backward()
print("its gradient:", z.grad.tolist())

z = torch.tensor([[1000.0, 0.0]], requires_grad=True)
loss = F.cross_entropy(z, torch.tensor([1]))
loss.backward()
print("cross_entropy:", loss.item(), "gradient:", z.grad.tolist())
