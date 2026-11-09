import torch

w = torch.tensor([2.0, -1.0], requires_grad=True)
x = torch.tensor([3.0, 4.0])
loss = ((w * x).sum() - 1.0) ** 2


def walk(fn, depth=0):
    print("  " * depth + type(fn).__name__)
    for child, _ in fn.next_functions:
        if child is not None:
            walk(child, depth + 1)


print("loss", loss.item())
walk(loss.grad_fn)
loss.backward()
print("w.grad", w.grad, " hand:", 2 * (w * x).sum().item() - 2 * 1.0, "* x")
