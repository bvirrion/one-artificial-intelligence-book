"""Exercise 5: an adapter of rank r fitting a change of rank k to one frozen layer, as in s02."""
import torch
from lab.lora import LoRALinear
from torch import nn

torch.set_num_threads(1)
print("change rank  adapter rank  loss after 600 steps")
for k in (2, 16):
    for r in (1, 2, 4, 16):
        torch.manual_seed(0)
        linear = nn.Linear(64, 64, bias=False).requires_grad_(False)
        x = torch.randn(256, 64)
        target = linear(x) + x @ (0.1 * torch.randn(64, k) @ torch.randn(k, 64))
        adapted = LoRALinear(linear, r=r, alpha=8.0, generator=torch.Generator().manual_seed(1))
        opt = torch.optim.Adam([adapted.A, adapted.B], lr=1e-2)
        for _ in range(600):
            loss = ((adapted(x) - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"{k:>11}  {r:>12}  {loss.item():.5f}")
