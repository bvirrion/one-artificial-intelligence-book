import torch

FUNCTIONS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu, "gelu": torch.nn.functional.gelu}
points = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0], requires_grad=True)
print(f"{'':10s}" + "".join(f"{p:>16.0f}" for p in points.tolist()))
for name, f in FUNCTIONS.items():
    y = f(points)
    slope = torch.autograd.grad(y.sum(), points)[0]
    print(f"{name:10s}" + "".join(f"{v:8.3f}/{s:<7.3f}" for v, s in zip(y.tolist(), slope.tolist(), strict=True)))
