import copy

import torch
from lab.images import load_digits
from lab.nets import small_resnet
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_digits()  # scikit-learn's bundled digits: no download
mean, std = train_x.mean(), train_x.std()
train_x, test_x = (train_x - mean) / std, (test_x - mean) / std
source, target, target_test = train_y < 7, train_y >= 7, test_y >= 7


def fit(model, groups, x, y, steps, seed=0):
    """Adam for a number of steps, each on 32 images drawn at random."""
    opt, g = torch.optim.Adam(groups), torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        batch = torch.randint(len(y), (32,), generator=g)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


def pretrain(labels):
    """A ResNet-8 trained on the digits 0-6 under the given labels, with a new head of 3."""
    torch.manual_seed(0)
    model = small_resnet(1, num_classes=7)
    fit(model, model.parameters(), train_x[source], labels, steps=600)
    model[-1] = torch.nn.Linear(64, 3)
    return model


def accuracy(model):
    with torch.no_grad():
        right = model(test_x[target_test]).argmax(1) == test_y[target_test] - 7
    return right.float().mean().item()


g = torch.Generator().manual_seed(0)
shuffled = train_y[source][torch.randperm(int(source.sum()), generator=g)]
starts = {"scratch": None, "source, true labels": pretrain(train_y[source]),
          "source, shuffled labels": pretrain(shuffled)}
x, y = train_x[target], train_y[target] - 7
for name, start in starts.items():
    scores = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = small_resnet(1, num_classes=3) if start is None else copy.deepcopy(start)
        few = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))[:30]
        groups = [{"params": model[-1].parameters(), "lr": 1e-3},
                  {"params": model[:-1].parameters(), "lr": 1e-3 if start is None else 1e-4}]
        scores.append(accuracy(fit(model, groups, x[few], y[few], steps=200, seed=seed)))
    seeds = " ".join(f"{s:.2f}" for s in scores)
    print(f"{name:23s}: 30 labels of 7, 8, 9 -> {sum(scores) / 5:.3f} (seeds: {seeds})")
