import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = train_x[:2000], train_y[:2000]
EPOCHS = 10


class Net(nn.Module):
    """784-256-256-10: an input layer, a list of hidden blocks, dropout, an output layer."""

    def __init__(self, depth=1):
        super().__init__()
        self.inp = nn.Linear(784, 256)
        self.blocks = nn.ModuleList(nn.Linear(256, 256) for _ in range(depth))
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(256, 10)

    def forward(self, images):
        h = torch.relu(self.inp(images.flatten(1)))
        for block in self.blocks:
            h = torch.relu(block(h))
        return self.out(self.drop(h))


def batches():
    """One epoch of (images, labels) in batches of 64, in a new random order."""
    order = torch.randperm(len(y))
    images, labels = x[order], y[order]
    return zip(images.split(64), labels.split(64), strict=True)


def loss_fn(out, labels):
    """The training loss: cross-entropy on the logits."""
    return F.cross_entropy(out, labels)


def evaluate(model):
    """Test accuracy, in evaluation mode."""
    model.eval()
    with torch.no_grad():
        accuracy = (model(test_x).argmax(1) == test_y).float().mean().item()
    model.train()
    return accuracy


def train(seed=0):
    """Adam at 0.001, cosine decay by epoch -> model, first loss, mean loss of each epoch."""
    torch.manual_seed(seed)
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    first, losses = None, []
    for _ in range(EPOCHS):
        total, count = 0.0, 0
        for images, labels in batches():
            loss = loss_fn(model(images), labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = loss.item() if first is None else first
            total, count = total + loss.item(), count + 1
        scheduler.step()
        losses.append(total / count)
    return model, first, losses


model, first, losses = train()
print(f"first loss {first:.3f}   loss by epoch {' '.join(f'{v:.3f}' for v in losses)}")
scores = [evaluate(train(seed)[0]) for seed in range(3)]
print(f"test accuracy over three seeds: {' '.join(f'{s:.3f}' for s in scores)}")
