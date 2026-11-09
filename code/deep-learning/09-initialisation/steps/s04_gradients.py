import torch
from lab.nets import mlp
from torch import nn
from torch.nn import functional as F


def gradient_norms(std):
    torch.manual_seed(0)
    x, y = torch.randn(1024, 256), torch.randint(0, 10, (1024,))
    model = mlp((256, *[256] * 20, 10), activation=nn.Tanh)
    layers = [m for m in model if isinstance(m, nn.Linear)]
    for layer in layers:
        nn.init.normal_(layer.weight, std=std)
        nn.init.zeros_(layer.bias)
    F.cross_entropy(model(x), y).backward()
    return [layer.weight.grad.norm().item() for layer in layers]


small, large = gradient_norms(0.01), gradient_norms(1.0)
print("layer   std 0.01    std 1.0")
for number in (1, 2, 5, 10, 15, 20, 21):
    print(f"{number:5d}   {small[number - 1]:.2e}   {large[number - 1]:.2e}")
print(f"std 1.0: the norm grows by {(large[0] / large[19]) ** (1 / 19):.2f} per layer, going back")

torch.manual_seed(0)
y = torch.randn(1_000_000) * 16.0 + 0.0
slope_squared = (1 - y.tanh() ** 2).pow(2).mean().item()
print(f"predicted from sqrt(n Var(w) E[slope^2]), with y of std 16: {(256 * slope_squared) ** 0.5:.2f}")
