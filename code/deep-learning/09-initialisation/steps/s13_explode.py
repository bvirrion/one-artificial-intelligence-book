import torch
from lab.nets import mlp
from torch import nn
from torch.nn import functional as F

for std in (0.01, 0.0884, 1.0, 10.0):
    torch.manual_seed(0)
    x, y = torch.randn(256, 256), torch.randint(0, 10, (256,))
    model = mlp((256, *[256] * 20, 10))
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=std)
            nn.init.zeros_(layer.bias)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    size = model[-1].weight.grad.abs().max().item()
    print(f"std {std:7.4f}  first loss {loss.item():.4g}  largest gradient in the last layer {size:.3g}")
