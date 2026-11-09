import torch
from lab.images import load_fashion
from lab.nets import init_kaiming, small_resnet
from torch.nn import functional as F

train_x, train_y, _, _ = load_fashion()
x, y = F.avg_pool2d(train_x[:20_000], 2), train_y[:20_000]  # 14 x 14, as in Listing s03


def train(model, lr, steps=1500, seed=0):
    """SGD with momentum on random batches of 64 -> mean loss of the last 100 steps."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    losses = []
    for _ in range(steps):
        batch = torch.randint(0, len(y), (64,), generator=g)
        loss = F.cross_entropy(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return sum(losses[-100:]) / 100


runs = [("plain", 1, "default", 0.01), ("plain", 1, "default", 0.1),
        ("plain", 1, "Kaiming", 0.01), ("plain", 7, "Kaiming", 0.01),
        ("residual", 1, "default", 0.01), ("residual", 7, "default", 0.01)]
for kind, n, start, lr in runs:
    torch.manual_seed(0)
    model = small_resnet(n, width=8, plain=kind == "plain", norm=False)
    if start == "Kaiming":
        init_kaiming(model)
    print(f"no norm, {kind:8s} {6 * n + 2:2d} layers, {start:7s} start, lr {lr}:"
          f"  last 100 steps {train(model, lr):.3f}")
