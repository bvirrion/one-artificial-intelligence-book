import torch
from lab.images import load_fashion
from torch import nn
from torch.nn import functional as F

train_x, train_y, test_x, test_y = load_fashion()
x, y = F.avg_pool2d(train_x[:20_000], 2), train_y[:20_000]  # 14 x 14
test_x = F.avg_pool2d(test_x, 2)


class Block(nn.Module):
    """Two 3x3 convolutions, each with batch norm; the first may halve the side."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        h = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(h)


def net(n, width=8, block=Block):
    """6n + 2 layers: a stem, three stages of n blocks at widths w, 2w, 4w, a mean head."""
    layers = [nn.Conv2d(1, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
    cin = width
    for stage in range(3):
        cout = width * 2**stage
        for i in range(n):
            layers.append(block(cin, cout, stride=2 if stage and i == 0 else 1))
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


def make_identity(block):
    """Set a block of equal widths to pass a non-negative input through, in eval mode."""
    with torch.no_grad():
        for conv, bn in ((block.conv1, block.bn1), (block.conv2, block.bn2)):
            conv.weight.zero_()
            for c in range(conv.out_channels):
                conv.weight[c, c, 1, 1] = 1.0
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0)
            bn.weight.fill_((1 + bn.eps) ** 0.5)
            bn.bias.zero_()


torch.manual_seed(0)
shallow, deep = net(1), net(3)
train(shallow)
deep[:3].load_state_dict(shallow[:3].state_dict())
deep[-1].load_state_dict(shallow[-1].state_dict())
for stage in range(3):
    deep[3 + 3 * stage].load_state_dict(shallow[3 + stage].state_dict())
    make_identity(deep[4 + 3 * stage])
    make_identity(deep[5 + 3 * stage])
shallow.eval()
deep.eval()
with torch.no_grad():
    gap = (deep(test_x[:1000]) - shallow(test_x[:1000])).abs().max().item()
print(f"8 layers trained, 20 layers built from them: outputs differ by at most {gap:.1e}")
print(f"training loss: 8 layers {scores(shallow)[0]:.3f}, 20 built {scores(deep)[0]:.3f}")
