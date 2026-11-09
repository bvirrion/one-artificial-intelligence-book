import torch
from torch import nn

WIDTHS = (512, 256, 128, 64, 32, 16)


def gains(rule):
    torch.manual_seed(0)
    layers = [nn.Linear(a, b, bias=False) for a, b in zip(WIDTHS, WIDTHS[1:], strict=False)]
    for layer in layers:
        n_out, n_in = layer.weight.shape
        var = {"fan in": 1 / n_in, "fan out": 1 / n_out, "both": 2 / (n_in + n_out)}[rule]
        nn.init.normal_(layer.weight, std=var**0.5)
    model = nn.Sequential(*layers)
    x = torch.randn(2048, WIDTHS[0], requires_grad=True)
    y = model(x)
    signal = torch.randn_like(y)
    (y * signal).sum().div(2048).backward()
    return y.std().item(), (x.grad * 2048).std().item()


print("a funnel of linear layers, widths", WIDTHS)
print("rule      output std (1 is held)   gradient std at the input (1 is held)")
for rule in ("fan in", "fan out", "both"):
    forward, backward = gains(rule)
    print(f"{rule:8s}  {forward:20.3f}   {backward:20.3f}")
