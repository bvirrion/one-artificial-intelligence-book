"""Predict the version counter after each line."""
import torch

x = torch.zeros(3)
print("start", x._version)
x[0] = 1
print("x[0] = 1", x._version)
y = x.view(-1)
y.add_(1)
print("y.add_(1), y a view of x", x._version)
z = x.clone()
z.add_(1)
print("z.add_(1), z a clone", x._version)
x.detach().add_(1)
print("x.detach().add_(1)", x._version)
x.data.add_(1)
print("x.data.add_(1)", x._version)
