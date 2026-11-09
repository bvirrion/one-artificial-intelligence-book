import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
                      nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    batch = torch.randint(0, len(x), (32,))
    loss = F.cross_entropy(model(x[batch]), train_y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()


def score():
    model.eval()
    with torch.no_grad():
        return (model(tx).argmax(1) == test_y).float().mean().item()


print(f"eval-mode accuracy after training: {score():.3f}")
model.train()
with torch.no_grad():
    for batch in torch.randperm(len(tx)).split(16):
        model(tx[batch])
print(f"after a validation pass in training mode, under no_grad: {score():.3f}")
model.train()
with torch.no_grad():
    for batch in torch.randperm(len(tx))[:320].split(16):
        model(1 - tx[batch])
print(f"after a robustness check on 320 inverted images, in training mode: {score():.3f}")
