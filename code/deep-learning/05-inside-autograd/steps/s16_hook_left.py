import torch
from sklearn.datasets import load_digits
from torch import nn

digits = load_digits()
X = torch.tensor(digits.data / 16.0, dtype=torch.float32)
Y = torch.tensor(digits.target)
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
net[0].weight.register_hook(lambda g: g * 0)
net[0].bias.register_hook(lambda g: g * 0)
first = net[0].weight.detach().clone()
opt = torch.optim.SGD(net.parameters(), lr=0.5)
for _ in range(200):
    loss = nn.functional.cross_entropy(net(X), Y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"loss {loss.item():.3f}, first layer moved {not torch.equal(first, net[0].weight)}")
print("grad is not None:", net[0].weight.grad is not None, " its largest entry:", net[0].weight.grad.abs().max().item())
print("hooks still on it:", len(net[0].weight._backward_hooks))
