import torch
from lab.nets import mlp
from torch import nn

torch.manual_seed(0)
x = torch.randn(1024, 256)
model = mlp((256, *[256] * 20, 10), activation=nn.Tanh)
for layer in model:
    if isinstance(layer, nn.Linear):
        nn.init.normal_(layer.weight, std=1.0)
        nn.init.zeros_(layer.bias)
outputs = []
for layer in model:
    if isinstance(layer, nn.Tanh):
        layer.register_forward_hook(lambda _m, _i, out: outputs.append(out.detach()))
with torch.no_grad():
    model(x)
print("start std 1.0: activations by layer")
for number in (1, 5, 10, 20):
    a = outputs[number - 1]
    near_ends = (a.abs() > 0.99).float().mean().item()
    slope = (1 - a**2).mean().item()
    print(f"  layer {number:2d}  std {a.std().item():.3f}  beyond 0.99 in size {near_ends:.3f}  mean slope {slope:.2e}")
