"""Fan in against fan out on a ReLU funnel: which size each one holds."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTHS = (512, 256, 128, 64, 32, 16)


def run(mode):
    torch.manual_seed(0)
    h = x = torch.randn(4096, WIDTHS[0], requires_grad=True)
    layers = []
    for a, b in zip(WIDTHS, WIDTHS[1:], strict=False):
        layer = nn.Linear(a, b, bias=False)
        nn.init.kaiming_normal_(layer.weight, mode=mode, nonlinearity="relu")
        layers.append(layer)
        h = F.relu(layer(h))
    (h * torch.randn_like(h)).sum().div(4096).backward()
    return h.pow(2).mean().sqrt().item(), (x.grad * 4096).std().item()


print("mode      output size   gradient size at the input")
for mode in ("fan_in", "fan_out"):
    forward, backward = run(mode)
    print(f"{mode:8s}  {forward:11.3f}   {backward:11.3f}")
