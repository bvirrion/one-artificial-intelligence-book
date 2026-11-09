import torch
from torch import nn


def build(rule, depth=50, width=32):
    layers = [nn.Linear(width, width, bias=False) for _ in range(depth)]
    for layer in layers:
        if rule == "gaussian":
            nn.init.normal_(layer.weight, std=width**-0.5)
        else:
            nn.init.orthogonal_(layer.weight)
    return nn.Sequential(*layers)


torch.manual_seed(0)
x, target_map = torch.randn(512, 32), torch.linalg.qr(torch.randn(32, 32)).Q
y = x @ target_map
for rule in ("gaussian", "orthogonal"):
    torch.manual_seed(1)
    model = build(rule)
    product = torch.eye(32)
    for layer in model:
        product = layer.weight.detach() @ product
    s = torch.linalg.svdvals(product)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    start = ((model(x) - y) ** 2).mean().item()
    for _ in range(500):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"{rule:10s}  largest and smallest stretch of the product {s[0]:.2e} {s[-1]:.2e}  "
          f"loss {start:.3f} -> {loss.item():.3f}")
