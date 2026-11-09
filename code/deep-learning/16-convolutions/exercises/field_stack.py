"""Exercise 3: receptive fields of three stacks of 16 channels, by the formula and by a gradient."""
import torch
from conv_steps import load
from torch import nn

receptive_field = load("s12_receptive_field", '\nprint("by the formula')["receptive_field"]
stacks = {"three 3x3": [(3, 1), (3, 1), (3, 1)], "one 7x7": [(7, 1)],
          "3x3, stride 2, 3x3": [(3, 2), (3, 1)]}
for name, layers in stacks.items():
    torch.manual_seed(0)
    model = nn.Sequential(*(nn.Conv2d(16, 16, k, stride=s) for k, s in layers))
    x = torch.randn(4, 16, 21, 21, requires_grad=True)
    out = model(x)
    out[:, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
    reach = x.grad.abs().sum(dim=(0, 1)) > 0
    side = reach.any(0).sum().item()
    count = sum(p.numel() for p in model.parameters())
    print(f"{name:20s} formula {receptive_field(layers):2d}  measured {side:2d}  parameters {count}")
