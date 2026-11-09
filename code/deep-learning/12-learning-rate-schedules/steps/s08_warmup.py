import torch
from lab.images import load_fashion
from lab.nets import init_kaiming
from lab.schedules import warmup_cosine
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)


def deep(norm):
    layers, width = [], 784
    for _ in range(8):
        layers += [nn.Linear(width, 256), *([nn.BatchNorm1d(256)] if norm else []), nn.ReLU()]
        width = 256
    return init_kaiming(nn.Sequential(*layers, nn.Linear(256, 10)))


def run(lr, warmup, seed, norm, epochs=5):
    torch.manual_seed(seed)
    model = deep(norm)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    step, worst = 0, 0.0
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(10000).split(64):
            for group in opt.param_groups:
                group["lr"] = warmup_cosine(step, epochs * 157, warmup, lr)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step, total = step + 1, total + loss.item()
            worst = max(worst, loss.item()) if epoch == 0 else worst
    with torch.no_grad():
        model.eval()
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    print(f"lr {lr}  warmup {warmup:3d}  seed {seed}  worst loss in epoch 1 {worst:8.2f}"
          f"  last epoch {total / 157:.3f}  test {accuracy:.3f}")


print("8 layers of 256, Adam, 5 epochs, cosine decay after the warmup")
for lr in (0.01, 0.02):
    for warmup in (0, 157):
        for seed in (0, 1):
            run(lr, warmup, seed, norm=False)
