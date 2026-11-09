import torch

A = torch.tensor([[3.0, 1.0], [1.0, 2.0]])
w = torch.tensor([1.0, -1.0], requires_grad=True)
v = torch.tensor([0.5, 2.0])
loss = 0.5 * w @ A @ w

g = torch.autograd.grad(loss, w, create_graph=True)[0]
print("gradient", g.tolist(), " A w", (A @ w).tolist(), " has a graph", g.grad_fn is not None)
hv = torch.autograd.grad(g @ v, w)[0]
print("Hv", hv.tolist(), " A v", (A @ v).tolist())
g2 = torch.autograd.grad(0.5 * w @ A @ w, w)[0]
print("without create_graph: has a graph", g2.grad_fn is not None)
