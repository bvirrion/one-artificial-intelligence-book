"""The small networks Book 3 trains. Later chapters add to the end of this file; what is here does not change."""
from torch import nn


def mlp(sizes, activation=nn.ReLU):
    """A multilayer perceptron: linear layers of these sizes, with an activation between each pair."""
    layers = []
    for a, b in zip(sizes, sizes[1:], strict=False):
        layers += [nn.Linear(a, b), activation()]
    return nn.Sequential(*layers[:-1])


def _reset(model, reset_weight):
    for layer in model.modules():
        if isinstance(layer, nn.Linear | nn.Conv2d):
            reset_weight(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
    return model


def init_xavier(model, gain=1.0):
    """Xavier initialisation in place: standard deviation gain * sqrt(2 / (fan_in + fan_out)), zero biases."""
    return _reset(model, lambda weight: nn.init.xavier_normal_(weight, gain=gain))


def init_kaiming(model):
    """Kaiming initialisation in place for ReLU: standard deviation sqrt(2 / fan_in), zero biases."""
    return _reset(model, lambda weight: nn.init.kaiming_normal_(weight, nonlinearity="relu"))


def small_cnn(in_channels, num_classes, width=16, size=28):
    """Two blocks of 3x3 convolution, ReLU and 2x2 max pooling, then one linear layer on the flattened maps.

    Images must be size x size with size a multiple of 4; at 28 x 28 and width 16 this is 20,490 parameters.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, width, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * width * (size // 4) ** 2, num_classes),
    )


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with batch norm, the input added back before the last ReLU unless plain.

    The first convolution may halve the side; a 1x1 projection then carries the input to the new shape.
    With norm=False the batch norms are left out and the convolutions get biases.
    """

    def __init__(self, cin, cout, stride=1, plain=False, norm=True):
        super().__init__()

        def bn(c):
            return nn.BatchNorm2d(c) if norm else nn.Identity()

        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=not norm)
        self.bn1 = bn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=not norm)
        self.bn2 = bn(cout)
        self.plain, self.shortcut = plain, nn.Identity()
        if not plain and (stride != 1 or cin != cout):
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=not norm), bn(cout))

    def forward(self, x):
        h = self.bn2(self.conv2(nn.functional.relu(self.bn1(self.conv1(x)))))
        return nn.functional.relu(h if self.plain else h + self.shortcut(x))


def small_resnet(depth_per_stage, width=16, in_channels=1, num_classes=10, plain=False, norm=True):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks at widths w, 2w, 4w (the side halved at the second
    and third), the mean of each map, and one linear layer. n = 1, 3, 7 give 8, 20 and 44 layers."""
    stem = [nn.Conv2d(in_channels, width, 3, padding=1, bias=not norm)]
    layers, cin = stem + ([nn.BatchNorm2d(width)] if norm else []) + [nn.ReLU()], width
    for stage in range(3):
        cout = width * 2**stage
        for i in range(depth_per_stage):
            layers.append(ResidualBlock(cin, cout, 2 if stage and i == 0 else 1, plain=plain, norm=norm))
            cin = cout
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, num_classes))
