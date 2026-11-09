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

model.eval()
with torch.no_grad():
    p = F.softmax(model(tx), dim=1)[torch.arange(len(tx)), test_y]
right = torch.where(p > 0.5)[0]
i = right[p[right].argmin()].item()
print(f"test image {i}, a {test_y[i].item()}: eval mode gives it probability {p[i].item():.3f}")
mates = [tx[test_y == c][:1] for c in range(10)]
with torch.no_grad():
    for mode in ("eval", "train"):
        model.train(mode == "train")
        answers = [model(torch.cat([tx[i : i + 1], m])).argmax(1)[0].item() for m in mates]
        print(f"{mode:5s} mode, in a batch of two with one image of class 0..9, the answer is: {answers}")
