import torch
from lab.nets import mlp
from torch import nn


def stds(n_var):
    torch.manual_seed(0)
    x = torch.randn(4096, 256)
    model = mlp((256, *[256] * 8), activation=nn.Tanh)
    out = []
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=(n_var / 256) ** 0.5)
            nn.init.zeros_(layer.bias)
            layer.register_forward_hook(lambda _m, _i, o: out.append(o.std().item()))
    with torch.no_grad():
        model(x)
    return out


for n_var in (0.25, 1.0, 1.44):
    print(f"n Var(w) = {n_var}: predicted std {n_var**0.5:.2f} to the power of the layer")
    measured = stds(n_var)
    for number in (1, 2, 4, 8):
        print(f"  layer {number}  predicted {n_var ** (number / 2):8.4f}  measured {measured[number - 1]:8.4f}")
