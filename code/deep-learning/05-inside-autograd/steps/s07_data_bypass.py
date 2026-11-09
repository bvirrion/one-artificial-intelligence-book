import torch

for how in ("clean", "data"):
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    x = torch.tensor([3.0, 4.0])
    y = (w * x).sum()
    if how == "data":
        x.data.add_(100.0)
    y.backward()
    print(f"{how:6s} y {y.item():5.1f}  version {x._version}  dy/dw {w.grad.tolist()}")

w = torch.tensor([1.0, 2.0], requires_grad=True)
h = w * 3
y = (h * h).sum()
h.data.add_(100.0)
y.backward()
print("edit of a kept activation: dy/dw", w.grad.tolist(), " true", (18 * w.detach()).tolist())
