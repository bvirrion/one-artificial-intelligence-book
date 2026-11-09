import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def train(sorted_batches):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    order = torch.argsort(y, stable=True)
    for _ in range(3):
        batches = [order[i : i + 64] for i in range(0, 10000, 64)] if sorted_batches else \
            list(torch.randperm(10000).split(64))
        for k in torch.randperm(len(batches)).tolist():
            loss = F.cross_entropy(model(x[batches[k]]), y[batches[k]])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        train_score = sum((model(x[b]).argmax(1) == y[b]).sum().item() for b in batches) / 10000
        train_loss = sum(F.cross_entropy(model(x[b]), y[b], reduction="sum").item() for b in batches) / 10000
        model.eval()
        test_score = (model(tx).argmax(1) == test_y).float().mean().item()
    return train_loss, train_score, test_score


for sorted_batches in (False, True):
    train_loss, train_score, test_score = train(sorted_batches)
    name = "one class per batch" if sorted_batches else "shuffled batches   "
    print(f"{name}  training mode: loss {train_loss:.3f}, accuracy {train_score:.3f}  test, eval mode {test_score:.3f}")
