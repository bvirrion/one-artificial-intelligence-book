import inspect

import torch
from lab.images import load_digits
from lab.nets import init_kaiming, mlp
from torch import nn
from torch.nn import functional as F

print(*inspect.getsource(nn.Linear.reset_parameters).splitlines()[4:8], sep="\n")

torch.manual_seed(0)
n = 1024
weight = nn.Linear(n, 1024).weight
print(f"Linear({n}, 1024): n Var(w) = {n * weight.var().item():.3f}, a third; Kaiming on ReLU wants 2")

x = torch.randn(1024, 256)
default, stds = mlp((256, *[256] * 21)), []
for layer in default:
    if isinstance(layer, nn.ReLU):
        layer.register_forward_hook(lambda _m, _i, o: stds.append(o.pow(2).mean().sqrt().item()))
with torch.no_grad():
    default(x)
print(f"default, ReLU: size of the activations at layer 1 {stds[0]:.3f}, 10 {stds[9]:.2e}, 20 {stds[19]:.2e}")

train_x, train_y, test_x, test_y = load_digits()
tr, te = train_x.flatten(1), test_x.flatten(1)
for depth in (5, 10, 20):
    for name in ("default", "Kaiming"):
        torch.manual_seed(0)
        model = mlp((64, *[64] * depth, 10))
        if name == "Kaiming":
            init_kaiming(model)
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        for _ in range(1000):
            loss = F.cross_entropy(model(tr), train_y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        accuracy = (model(te).argmax(1) == test_y).float().mean().item()
        print(f"digits, depth {depth:2d}, {name:8s} test accuracy {accuracy:.3f}")
