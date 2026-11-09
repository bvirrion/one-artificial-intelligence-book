import torch

w = torch.tensor(3.0, requires_grad=True)
h = w * 2
h.retain_grad()
g = h * 5
y = g + 1
y.backward()
print("w: leaf", w.is_leaf, " grad", w.grad)
print("h: leaf", h.is_leaf, " grad", h.grad, " (we asked for it)")
print("g: leaf", g.is_leaf, " grad", g.grad)
