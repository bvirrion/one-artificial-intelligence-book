import torch
from lab.images import make_spirals
from lab.nets import mlp
from torch import nn

x, y = make_spirals(600, seed=0)
torch.manual_seed(0)
model = mlp((2, 64, 64, 2))
for p in model.parameters():
    torch.nn.init.zeros_(p)
opt = torch.optim.SGD(model.parameters(), lr=0.3)
for step in range(1001):
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss.item():.4f}")
print("largest gradient reaching the first layer:", model[0].weight.grad.abs().max().item())
print("largest weight anywhere:", max(p.abs().max().item() for p in model.parameters()))
