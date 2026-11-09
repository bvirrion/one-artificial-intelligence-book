"""Count parameters by hand, then check."""
from lab.micro import Linear, ReLU, Sequential

for sizes in ((64, 10), (64, 128, 10), (64, 128, 128, 10)):
    layers = []
    for a, b in zip(sizes, sizes[1:], strict=False):
        layers += [Linear(a, b), ReLU()]
    print(sizes, Sequential(*layers[:-1]).num_parameters())
