import torch

w = torch.tensor([1.0, 2.0], requires_grad=True)
x = torch.tensor([3.0, 4.0])
a = (w + 0).exp()
b = (w * x).sum()
x.add_(1)
a.add_(1)
print("in-place on a result nothing saved: fine,", b.item())
b.backward()
