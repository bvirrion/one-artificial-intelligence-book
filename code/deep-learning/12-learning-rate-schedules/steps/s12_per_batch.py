import torch
from lab.images import load_fashion
from lab.nets import mlp
from lab.schedules import warmup_cosine
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
STEPS_PER_EPOCH = 157


def train(lr_at, epochs=10, seed=0):
    """SGD with momentum 0.9 on a 784-128-10 network; lr_at(step) sets the learning rate of every step."""
    torch.manual_seed(seed)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    step, losses = 0, []
    for _ in range(epochs):
        total = 0.0
        for batch in torch.randperm(10000).split(64):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step, total = step + 1, total + loss.item()
        losses.append(total / STEPS_PER_EPOCH)
    with torch.no_grad():
        accuracy = (model(tx).argmax(1) == test_y).float().mean().item()
    return losses, accuracy


def show(name, losses, accuracy):
    print(f"{name:22s} loss at epochs 1 4 7 10: {' '.join(f'{v:.3f}' for v in losses[::3])}  test {accuracy:.3f}")


def per_epoch(step):
    return warmup_cosine(step // STEPS_PER_EPOCH, total_steps=10, warmup_steps=1, lr=0.1)


def per_batch(step):
    return warmup_cosine(step, total_steps=10, warmup_steps=1, lr=0.1)


for step in (0, 5, 9, 10, 156, 157, 800):
    print(f"step {step:3d}  intended lr {per_epoch(step):.4f}  used lr {per_batch(step):.4f}")
show("intended, per epoch", *train(per_epoch))
show("stepped per batch", *train(per_batch))
