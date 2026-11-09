import torch

w = torch.tensor([3.0, -4.0], requires_grad=True)
h = w * 2
seen = []
handle = h.register_hook(lambda g: seen.append(g.clone()))
(h * h).sum().backward()
print("the gradient at h was", seen[0].tolist(), " w.grad", w.grad.tolist())
handle.remove()

w = torch.tensor([3.0, -4.0], requires_grad=True)
w.register_hook(lambda g: g.clamp(-1.0, 1.0))
(w * w).sum().backward()
print("clipped by a hook:", w.grad.tolist())


def reverse(x):
    y = x.view_as(x)
    y.register_hook(lambda g: -g)
    return y


w = torch.tensor(2.0, requires_grad=True)
(reverse(w) * 5).backward()
print("gradient reversal:", w.grad.item())
