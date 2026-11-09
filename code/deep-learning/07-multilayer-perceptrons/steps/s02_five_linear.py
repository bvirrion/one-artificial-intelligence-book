import torch
from lab.images import make_spirals
from torch import nn

x, y = make_spirals(600, seed=0)
test_x, test_y = make_spirals(600, seed=1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 32), nn.Linear(32, 32), nn.Linear(32, 32), nn.Linear(32, 32), nn.Linear(32, 2))
opt = torch.optim.SGD(model.parameters(), lr=0.05)
for _ in range(3000):
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
accuracy = (model(test_x).argmax(1) == test_y).float().mean()
print(f"five linear layers: loss {loss.item():.3f}, test accuracy {accuracy:.3f}")

A, c = torch.eye(2), torch.zeros(2)
for layer in model:
    A = layer.weight @ A
    c = layer.weight @ c + layer.bias
gap = (model(test_x) - (test_x @ A.T + c)).abs().max()
print("all of it, as one matrix:\n", A.detach().numpy().round(3))
print("and one shift:", c.detach().numpy().round(3))
print(f"largest difference from the 5-layer output: {gap.item():.1e}")
print(f"parameters: {sum(p.numel() for p in model.parameters())} doing the work of 6")
