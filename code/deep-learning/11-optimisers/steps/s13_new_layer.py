import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
body = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
opt = torch.optim.Adam(body.parameters(), lr=0.01)
head = nn.Linear(64, 10)
model = nn.Sequential(body, head)
start = head.weight.detach().clone()
for _ in range(300):
    loss = F.cross_entropy(model(x), train_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
accuracy = (model(tx).argmax(1) == test_y).float().mean()
print(f"loss {loss.item():.3f}  test accuracy {accuracy:.3f}")
moved = (head.weight - start).abs().max()
print(f"the head moved by {moved:.3f}; its gradient has size {head.weight.grad.norm():.2f}")
