import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, r: int = 4, alpha: float = 8.0, generator=None):
        super().__init__()
        self.linear = linear
        self.r, self.scale, self.on, self.merged = r, alpha / r, True, False
        self.A = nn.Parameter(torch.empty(r, linear.in_features))
        self.B = nn.Parameter(torch.zeros(linear.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=generator)

    def forward(self, x):
        y = self.linear(x)
        if self.on and not self.merged:
            y = y + self.scale * (x @ self.A.T) @ self.B.T
        return y


torch.manual_seed(0)
linear = nn.Linear(64, 64, bias=False).requires_grad_(False)
x = torch.randn(256, 64)
# the layer, plus a change of rank 2
target = linear(x) + x @ (0.1 * torch.randn(64, 2) @ torch.randn(2, 64))
adapted = LoRALinear(linear, r=4, alpha=8.0)
print("largest difference from the frozen layer at the start: "
      f"{(adapted(x) - linear(x)).abs().max().item()}")
print(f"parameters: frozen {linear.weight.numel()}, adapter "
      f"{adapted.A.numel() + adapted.B.numel()}")
opt = torch.optim.Adam([adapted.A, adapted.B], lr=1e-2)
for step in range(301):
    loss = ((adapted(x) - target) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    if step % 100 == 0:
        sizes = f"A {adapted.A.grad.norm().item():.4f}  B {adapted.B.grad.norm().item():.4f}"
        print(f"step {step:>3}  loss {loss.item():.5f}  gradient size {sizes}")
    opt.step()
