"""Exercise 8: a pre-activation block, batch norm and ReLU before each convolution and nothing after the sum."""
import torch
from res_steps import load
from torch import nn
from torch.nn import functional as F

names = load("s07_residual")
Block, net, train, scores = names["Block"], names["net"], names["train"], names["scores"]


class PreBlock(Block):
    def __init__(self, cin, cout, stride=1, plain=False):
        super().__init__(cin, cout, stride, plain)
        self.bn1 = nn.BatchNorm2d(cin)
        if not isinstance(self.shortcut, nn.Identity):
            self.shortcut = self.shortcut[0]

    def forward(self, x):
        h = self.conv1(F.relu(self.bn1(x)))
        h = self.conv2(F.relu(self.bn2(h)))
        return h + self.shortcut(x)


for name in ("post-activation", "pre-activation"):
    torch.manual_seed(0)
    names["Block"] = PreBlock if name.startswith("pre") else Block
    model = net(7)
    losses = train(model)
    print(f"{name:15s} 44 layers: last 100 steps {sum(losses[-100:]) / 100:.3f},"
          f" all training images {scores(model)[0]:.3f}")
