import torch
from torch import nn

w = nn.Parameter(torch.tensor(1.0))
opt = torch.optim.SGD([w], lr=0.1)
for step in range(3):
    (3 * w).backward()
    print(f"step {step}, no reset: grad {w.grad.item()}")
opt.zero_grad()
print("after zero_grad:", w.grad)
(0.5 * (3 * w)).backward()
(0.5 * (3 * w)).backward()
print("two halves, then one step:", w.grad.item())
