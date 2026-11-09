import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = F.avg_pool2d(train_x[:20_000], 2), train_y[:20_000]  # 14 x 14
test_x = F.avg_pool2d(test_x, 2)


class Block(nn.Module):
    """Two 3x3 convolutions, each with batch norm; the input is added back unless plain."""

    def __init__(self, cin, cout, stride=1, plain=False):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.plain, self.shortcut = plain, nn.Identity()
        if not plain and (stride != 1 or cin != cout):  # a 1x1 projection to the new shape
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(cout))

    def forward(self, x):
        h = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(h if self.plain else h + self.shortcut(x))


def net(n, width=8, plain=False):
    """6n + 2 layers: a stem, three stages of n blocks at widths w, 2w, 4w, a mean head."""
    layers = [nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
    cin = width
    for stage in range(3):
        cout = width * 2**stage
        for i in range(n):
            layers.append(Block(cin, cout, stride=2 if stage and i == 0 else 1, plain=plain))
            cin = cout
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, 10))


def train(model, steps=1500, lr=0.05, seed=0):
    """SGD with momentum on random batches of 64 -> the loss at every step."""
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
    return losses


def scores(model):
    """Loss on all 20,000 training images, and test accuracy, in evaluation mode."""
    model.eval()
    with torch.no_grad():
        train_loss = sum(F.cross_entropy(model(a), b, reduction="sum").item()
                         for a, b in zip(x.split(2000), y.split(2000), strict=True)) / len(y)
        right = sum((model(a).argmax(1) == b).sum().item()
                    for a, b in zip(test_x.split(2000), test_y.split(2000), strict=True))
    model.train()
    return train_loss, right / len(test_y)


def block_grads(model):
    """Gradient norm of each block's weights, on the first 256 training images."""
    model.zero_grad()
    F.cross_entropy(model(x[:256]), y[:256]).backward()
    blocks = [b for b in model if isinstance(b, Block)]
    return [sum(p.grad.norm() ** 2 for p in b.parameters()).sqrt().item() for b in blocks]


for plain in (True, False):
    torch.manual_seed(0)
    model = net(3, plain=plain)
    before = block_grads(model)
    train(model)
    after = block_grads(model)
    name = "plain" if plain else "residual"
    print(f"{name:8s} start " + " ".join(f"{v:.3f}" for v in before))
    print(f"{name:8s} end   " + " ".join(f"{v:.3f}" for v in after))
    model.eval()
    same = [isinstance(b, Block) and b.conv1.in_channels == b.conv1.out_channels
            and b.conv1.stride == (1, 1) for b in model]  # the blocks that keep the shape
    kept = [i for i, keeps in enumerate(same) if keeps]
    drops = []
    for i in kept:
        dropped = nn.Sequential(*model[:i], *model[i + 1:])
        drops.append(scores(dropped)[1])
    print(f"{name:8s} test accuracy {scores(model)[1]:.3f}; one block dropped: "
          + " ".join(f"{a:.3f}" for a in drops))
