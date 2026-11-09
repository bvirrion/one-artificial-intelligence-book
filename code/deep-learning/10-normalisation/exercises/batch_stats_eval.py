"""track_running_stats=False: the layer uses batch statistics at test time too. One image alone gets what answer?"""
import torch
from lab.images import load_digits
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64, track_running_stats=False), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    batch = torch.randint(0, len(x), (32,))
    loss = F.cross_entropy(model(x[batch]), train_y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()
model.eval()
with torch.no_grad():
    print(f"whole test set as one batch: accuracy {(model(tx).argmax(1) == test_y).float().mean().item():.3f}")
    try:
        model(tx[:1])
    except ValueError as error:
        print("one image, in eval mode:", error)
    twice = torch.stack([model(tx[i : i + 1].repeat(2, 1))[0] for i in range(len(tx))])
    print(f"each image sent twice: accuracy {(twice.argmax(1) == test_y).float().mean().item():.3f}, "
          f"distinct answers {twice.argmax(1).unique().tolist()}")
