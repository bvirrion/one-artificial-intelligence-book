"""The batch-dependence bound: how much one example's normalised value and answer move with its batch-mates."""
import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
feature = x[:, 36]
sigma = feature.std(correction=0).item()
print(f"one pixel over the training set: mean {feature.mean().item():.3f}, sigma {sigma:.3f}")
g = torch.Generator().manual_seed(0)
print("    n   std of the batch mean   sigma/sqrt(n)   std of one image's normalised value")
for n in (2, 4, 8, 16, 32, 64, 128, 256):
    means, values = [], []
    for _ in range(2000):
        batch = feature[torch.randint(0, len(feature), (n,), generator=g)]
        batch[0] = feature[0]
        means.append(batch.mean())
        values.append((batch[0] - batch.mean()) / torch.sqrt(batch.var(correction=0) + 1e-5))
    spread_mean, spread_value = torch.stack(means).std().item(), torch.stack(values).std().item()
    print(f"{n:5d}   {spread_mean:20.4f}   {sigma / n**0.5:13.4f}   {spread_value:10.4f}")

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    batch = torch.randint(0, len(x), (32,))
    loss = F.cross_entropy(model(x[batch]), train_y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()
model.eval()
with torch.no_grad():
    reference = F.softmax(model(tx), dim=1)
model.train()
print("    n   mean change of the probabilities, training mode against eval mode, over 100 images")
with torch.no_grad():
    for n in (2, 4, 8, 16, 32, 64, 128):
        changes = []
        for i in range(100):
            mates = tx[torch.randint(0, len(tx), (n - 1,), generator=g)]
            p = F.softmax(model(torch.cat([tx[i : i + 1], mates])), dim=1)[0]
            changes.append((p - reference[i]).abs().sum())
        print(f"{n:5d}   {torch.stack(changes).mean().item():.4f}")
