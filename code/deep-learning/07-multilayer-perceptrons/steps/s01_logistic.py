import torch
from lab.images import make_spirals
from torch import nn

x, y = make_spirals(600, seed=0)
test_x, test_y = make_spirals(600, seed=1)
torch.manual_seed(0)
model = nn.Linear(2, 2)
opt = torch.optim.SGD(model.parameters(), lr=0.3)
for _ in range(3000):
    loss = nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
accuracy = (model(test_x).argmax(1) == test_y).float().mean()
print(f"logistic regression: loss {loss.item():.3f}, test accuracy {accuracy:.3f}")
