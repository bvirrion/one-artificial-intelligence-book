import torch

w = torch.tensor(3.0, requires_grad=True)
y = (w * w).exp()
y.backward(retain_graph=True)
print("first", w.grad.item())
y.backward()
print("second, added on top:", w.grad.item())
y.backward()
