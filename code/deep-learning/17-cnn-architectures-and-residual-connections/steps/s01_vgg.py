import torch
from lab.nets import small_cnn
from torch import nn

C = 32


def conv(k):
    return nn.Conv2d(C, C, k, bias=False)


def count(module):
    return sum(p.numel() for p in module.parameters())


def field(model, side=31):
    """Width of the input region the centre output depends on, read from a gradient."""
    x = torch.randn(2, C, side, side, requires_grad=True)
    out = model(x)
    out[:, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
    return (x.grad.abs().sum(dim=(0, 1)) > 0).any(0).sum().item()


stacks = {"one 5x5": conv(5), "two 3x3": nn.Sequential(conv(3), nn.ReLU(), conv(3)),
          "one 7x7": conv(7),
          "three 3x3": nn.Sequential(conv(3), nn.ReLU(), conv(3), nn.ReLU(), conv(3))}
for name, stack in stacks.items():
    print(f"{name:10s} field {field(stack)}   parameters {count(stack):6d}")
print(f"small_cnn of chapter 16: {count(small_cnn(1, 10))} parameters,"
      f" {count(small_cnn(1, 10)[-1])} of them in the last layer")
