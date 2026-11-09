import torch
from lab.nets import mlp
from torch import nn


def profile(model, x, kind=nn.Tanh):
    stds, hooks = [], []
    for layer in model:
        if isinstance(layer, kind):
            hooks.append(layer.register_forward_hook(lambda _m, _i, out: stds.append(out.std().item())))
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()
    return stds


torch.manual_seed(0)
x = torch.randn(1024, 256)
model = mlp((256, *[256] * 20, 10), activation=nn.Tanh)
for layer in model:
    if isinstance(layer, nn.Linear):
        nn.init.normal_(layer.weight, std=0.01)
        nn.init.zeros_(layer.bias)
stds = profile(model, x)
print("start std 0.01: activation std by layer")
for number in (1, 2, 3, 5, 10, 15, 20):
    print(f"  layer {number:2d}  {stds[number - 1]:.3e}")
